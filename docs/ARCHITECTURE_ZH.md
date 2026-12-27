# CorollaryCU 架构与算法规范

> 版本：`0.1.0` · 代码根目录：`src/corollary_cu/` · 本文所有参数默认值均直接对应 `config.py` 源码。

---

## 1. 设计总则与不可妥协的不变量

CorollaryCU 不是一个新的端到端权重模型，而是一个**模型无关的实时闭环操作系统级运行时（runtime / harness）**。它服务于一个核心发现：Computer Use 的失败常常不是模型“看不懂屏幕”，而是**在错误的时间、对错误的画面、用被旧历史污染的坐标、发出了已经不再有效的动作**。

四条最高级不变量（在代码层强制执行，而非靠提示词祈祷）：

1. **最新帧优先，拒绝 FIFO 截图积压（Latest-Only Mailbox）**  
   采集器写入单槽邮箱（`capture/mailbox.py`），消费者醒来只拿最新帧；慢 VLM 绝不按 FIFO 队列依次处理 3 秒前积压的旧截图。多消费者回看历史的时间窗口由环形缓冲 `StreamHub`（默认 160 帧）提供，但决策读取永远跳到 `latest()`。
2. **历史管意图，当前帧管位置（Spatial Evidence Isolation）**  
   `DecoupledGrounder.ground_current(frame, target_query, ...)` 的函数签名中**不存在历史截图参数**。它接收的 `frame` 是规划器返回后重新从流中取出的最新帧，而不是开始慢规划那一拍的旧帧（避免规划器想了几秒后还在点击开局时的旧像素位置）。
3. **有效性不等于年龄（Validity ≠ Age）**  
   动作是否过期按 NightWatch 形式化定义：$v(a_k, o_k) > v(a_k, s(t_{\text{act}}))$——在观测时刻有效、在发射时刻已失效，才叫 stale。静态屏幕上 3 秒前规划的动作若目标区域像素未变仍允许执行；反之哪怕只过了 100ms，弹窗盖住了目标也必须作废。
4. **动作派发不等于任务成功（L1 ≠ L4 ≠ L5）**  
   每次执行显式产出 `EvidenceLevel`（`NONE=0` 到 `L5_BUSINESS=5`）。模型自称 `"done"` 而没有外部业务验证器确认时，运行状态只能记为 `model_claimed_done_unverified`，绝不标记为 `success=True` 的 L5 验证通过。

---

## 2. 多时钟并发模型

```
 ┌──────────────────────────  CaptureSource (mss / CDP screencast / video file / sim) ─────────────────────────┐
 │                                                                                                              │
 ▼                                                                                                              │
 LatestOnlyMailbox ──► StreamHub (ring=160) ──┬───────────────────────────────────────────────────────────┐
                                             │                                                           │
                          ┌──────────────────▼─────────────────┐                        ┌────────────────▼───────────────┐
                          │ 60Hz 视网膜快环 (_retina_loop)      │                        │ 50ms 边带感知循环 (_sidecar)   │
                          │ CorollaryEngine.process(f, tracks) │◄─── MotorEvent 副本 ── │ ① 外感受 ROI OCR (并发 gather) │
                          │ - 亮度适应 + 形态学滤波            │   (动作派发前投递)      │ ② 900ms 全量按钮+文本 OCR     │
                          │ - 模板空间重映射扣除 reafference   │                        │ 双通道单调时间戳写入 tracker   │
                          │ - tracker.remap(dx, dy) 预迁移     │                        │ cv_button + tesserocr 专用池   │
                          │ - orienting_reflex -> 中断事件     │                        └───────────────┬────────────────┘
                          └──────────────────┬─────────────────┘                                        │
                                             │ Event: _interrupt_event                                  │ CandidateTracker
                                             ▼                                                         ▼
                          ┌───────────────────────────────────────────────────────────────────────────────┐
                          │ 事件驱动行动调度（CorollaryRuntime.run 主协程）                                │
                          │  TIER 1 程序性技能 SkillLibrary (仅 L4/L5 验证晋升)                            │
                          │  TIER 2 预案图 ContingencyRuntime (守卫路由 → 火控参数绑定，零慢模型解码)        │
                          │  TIER 3 慢规划器 _plan_interruptibly (可被中断取消，超时/作废不进轨迹)           │
                          └──────────────────┬────────────────────────────────────────────────────────────┘
                                             │ Action (语义目标 / cid / screen x,y / overview_model x,y)
                                             ▼
                          ┌───────────────────────────────────────────────────────────────────────────────┐
                          │ 统一动作闸门 (_prepare_and_execute)                                           │
                          │  最新帧 PreCommitGuard → 风险分类 RiskClassifier → 审批令牌 ApprovalLedger     │
                          │  → 投递 corollary.post_motor → 驱动 execute → 事件驱动 wake/settle            │
                          │  → 局部效果 L3 / 显式后置条件 L4 / 业务验证器 L5                               │
                          └───────────────────────────────────────────────────────────────────────────────┘
```

### 2.1 快环时间预算
- 视网膜快环目标 60Hz（周期 16.7ms），默认分析分辨率宽 `analysis_width = 640`（720p 下灰度图为 640×360）。
- 实测纯自我滚动帧 `CorollaryEngine.process` 在 2 核 CPU 上均值约 **9.2ms/帧**（含模板匹配扣除），未触发滚动先验的普通帧更短（无 `matchTemplate` 分支）。若消费者落后超过 12 帧，按均匀抽样补算运动状态并保证最后一帧精确计算，避免无限追赶。
- 快环里**绝不运行 OCR、绝不调用网络**。所有重计算放在 `_sidecar_loop` 的后台线程池里异步执行。

---

## 3. 伴随放电与视网膜计算（`perception/corollary.py`）

### 3.1 传感器时钟域统一
`CorollaryEngine.process` 的所有时间窗口（motor TTL、epoch 防抖间隔、静默计时）一律使用 **`frame.timestamp_ms`（传感器捕获时间戳）**，而不使用处理时刻的墙钟 `now_ms()`。墙钟只用于测量 `processing_ms = now_ms() - t_wall_start`。因此离线回放、加速模拟和实时采集共享同一套物理时间语义。调用方投递 `MotorEvent` 时 `issued_ms` 必须与 `frame.timestamp_ms` 处于同一时钟域（运行时用统一 `now_ms()` 单调时钟域；虚拟时间模拟器用虚拟时间戳域）。

### 3.2 亮度适应与瞬态掩膜
$$
\Delta I_t(x,y) = \left(G_t(x,y) - \tilde G_{t-1}(x,y)\right) - \operatorname{median}_{u,v}\left(G_t(u,v) - \tilde G_{t-1}(u,v)\right)
$$
其中 $\tilde G_{t-1}$ 为前一帧灰度（在启用自运动补偿时可为重映射后的参考帧）。扣除中位亮度差吸收整体压暗/提亮（如模态遮罩 alpha 渐变带来的全局亮度漂移）。二值变化掩膜为 $\mathbb{1}[|\Delta I_t| \ge 14]$，再经 $2\times2$ 形态学开运算滤除光标 1px 闪烁。

### 3.3 模板空间重映射扣除（仅在滚动/拖动 motor 先验激活时）
设存在活跃 motor event `m`（`m.kind ∈ {scroll, drag_pan}` 且 `m.issued_ms ≤ t ≤ m.issued_ms + m.ttl_ms`）：
1. 将屏幕划分为**无重叠 64×64 瓦片**铺满全图（无网格缝隙）。
2. 仅对原始变化像素占比 ≥6% 的瓦片 $T$，以前一帧对应瓦片为模板，在当前帧以该位置为中心 ±52px 窗口内做归一化互相关匹配：
   $$d^* = \arg\max_{\|d\|_\infty \le 52} \operatorname{NCC}\big(P_{\text{prev}}(T),\, I_{\text{cur}}(T \oplus d)\big)$$
   取 `cv2.TM_CCOEFF_NORMED` 最大值 `maxv`。
3. 双重验证（对应关系 + 像素残差）：
   - 要求 `maxv ≥ 0.72`；
   - 要求平移后真实像素残差中差值 >14 灰阶的比例 `resid(T, d*) ≤ 0.35`。
   - 满足则整块瓦片标记为 `reaf_mask`（reafference，由自我运动平移解释）。跳过平移后源点落在画面外的边界瓦片（保守地不盲目外推，宁可留作残差也不误消）。
4. 外感受残差比例（受习惯化权重 $w_{\text{cell}} \in [0,1]$ 调节）：
   $$\text{exafference\_frac} = \frac{\sum_{x,y} \big(\text{external\_mask}(x,y)\cdot w_{\text{cell}}(x,y)\big)}{H \cdot W}$$
5. **候选空间重映射**：所有被解释瓦片的位移 `(dx, dy)` 取中位数乘缩放因子换算回屏幕像素，传给 `tracker.remap(dx_px, dy_px)`，立即把已知候选框平移到当前视口位置（LIP/FEF remapping 的工程对应）。

### 3.4 习惯化（Habituation）而非硬屏蔽
长期频繁活动但幅度可预测的网格块（如时钟数字、滚动跑马灯）按学习率 `lr=0.06` 维护活动占空比 EMA `occ` 与幅度均值/方差。当 `occ > 0.45` 且当前幅度**未显著超过历史基线**（`amp ≤ max(55, μ_amp + 3σ_amp + 12)` 时视为可习惯化），其残差权重降为 `habituation_suppress=0.35`。**一旦出现超出历史方差的大幅突变（surprise），立即恢复满权重 1.0**——避免把习惯性噪声区域的突发事件永久屏蔽掉。

### 3.5 状态纪元与定向反射的分离
- **状态纪元 `epoch`**：在 `orienting_reflex`（外感受模态/大幅新异块）或显著外部变化时递增；常规自我滚动平移（被 `reaf_mask` 解释的部分）**不增加状态纪元**。
- **定向反射 `orienting_reflex`**：满足模态疑似块（紧凑矩形区域占屏 ≥4%、填充率 ≥0.55、宽高达标）或纯外感受变化率 ≥ `orienting_change_frac`（默认 1.8%）且未在 120ms 去抖窗口内时触发。运行时收到它即 `set()` `_interrupt_event` 打断慢规划。

---

## 4. 候选追踪与局部 OCR 可靠性工程

这一部分包含我们在端到端测试中真实踩坑后修出的四个机制，每个都有防回归单测：

1. **双源候选（彩色按钮 ROI OCR + 全屏稀疏文本 OCR）**  
   白字彩色按钮（如蓝底 `Accept`、绿底 `Open Row Kappa`）在全屏灰度稀疏 OCR 中极易漏检。`cv_button_candidates` 用 HSV 饱和度 >95、面积/长宽比与轮廓填充率 >0.72 筛出按钮几何区域，再以 `single_line=True`（`PSM.SINGLE_LINE`）逐块 OCR，自动尝试两种亮度极性（均值亮度阈值 135 决定先试正色还是反色；结果为空或平均置信度 <62% 自动试另一极性取更优），对深色按钮和亮绿色按钮都稳定识别（实测 `Accept 接受` 置信度 94，`Confirm Identity` 置信度 0.96，`Open Row Kappa` 置信度 0.97）。

2. **专用 2 线程 C++ OCR 池 + 队列零积压 + 超时释放信号量**  
   `OcrEngine` 持有专用 `ThreadPoolExecutor(max_workers=2)`，线程局部缓存 `PyTessBaseAPI(lang, psm)`（每种语言和版面模式只初始化一次，省去每次约 300ms 的语言数据加载）。  
   `read_async` 顺序为：**先 `async with self._sem`（Semaphore(2)）→ 再 `loop.run_in_executor(self._pool, ...)` → 外层 `asyncio.wait_for(..., timeout=3.0s)`**。  
   这保证执行器工作队列里最多只有 2 个任务（绝不在池里排几十个过期截图的 OCR 任务造成积压），且超时立即释放信号量，不会像默认共享 `asyncio.to_thread` 那样因跨任务执行器争用出现悬挂锁死。内容哈希缓存键 = `(量化亮度块哈希, 框坐标)`，静止不变区域重复 OCR 直接命中内存缓存（实测 4 ROI 并发缓存命中均值 1.6ms）。

3. **双通道单调写入守卫（防止“慢旧任务覆盖快新结果”）**  
   全量慢扫描与快 ROI 扫描是并发飞在空中的异步任务。慢扫描依据的帧可能更早、但后完成。`_apply_tracker_scan` 对**全量通道**与**快 ROI 通道分别**维护 `_last_full_write_ts` 与 `_last_roi_write_ts`：某通道新结果的 `frame_ts_ms` 若比该通道上次写入时间早超过 40ms，整批丢弃；两通道互不挤占（避免快扫把全扫全饿死）。

4. **漏检滞后（Miss Hysteresis）与发射时刻像素复核**  
   - `CandidateTracker.update` 匹配代价为匈牙利算法下的 $0.65(1-\mathrm{IoU}) + 0.35(1-\mathrm{labelSim}) < 0.62$；另有第二趟强身份关联处理同名按钮瞬移（`sim ≥ 0.85, dt ≤ 0.6s, dist < 700px`），避免瞬移产生两个同名旧新轨迹。
   - 全量扫描未匹配上的候选 `miss_count += 1`，**连续 2 次未命中且距最后观测 >250ms** 才标 `visible=False`；匹配成功立即清零 `miss_count`。
   - 但**漏检滞后绝不能导致点诱饵**：追踪表里的 `c.label` 是历史读到的文字，目标移走、诱饵搬进旧框后，`c.label` 仍是旧字！因此：
     - `DecoupledGrounder` 的本地候选命中路径，必须在**当前帧候选框 ROI 内重新 OCR** 验证 `target_query` 仍出现（相似度 ≥0.58），否则不信旧框，走当前帧彩色按钮重新检测；
     - `PreCommitGuard` 对带 `cid` 的点击若配置了 `ocr_engine`，在发射前当前帧候选框内强制做局部 OCR 验证 `expected_label` 相似度 ≥0.55，不通过返回 `aborted_guard (candidate_label_not_in_live_pixels)`。  
     回归测试 `test_stale_candidate_label_does_not_click_decoy` 验证塞入旧位置假候选时点击落在真实新目标 B 内而不碰旧位置诱饵。

---

## 5. 中央凹证据打包与四种坐标空间

### 5.1 注册表与提示词预算分离
`FoveatedBuilder.build` 生成的 `ObservationPacket`：
- `packet.candidates` 保留最多 **120 个**活跃可见候选供程序内规划器完整搜索；
- `packet.candidate_table(max_rows)` 仅在**生成提示词字符串**时截断到 `candidate_table_rows`（默认 32）行，格式为紧凑的 `cid|role|label|bbox_px`。
（此前把 `packet.candidates` 本身截成 32 行导致高优先级滚动列表挤掉弹窗按钮，现已分离并有测试保障。）

### 5.2 图像证据模式与 token 预算拟合
- `mode="foveated"`：一张低分辨率概览图（`overview_max_side=1024` JPEG）+ 最多 `max_crops=3` 张高分辨率上下文裁切（NMS IoU<0.45 去重，保持原生像素细节，长边最大 720px），每张裁切附带独立 `AffineMap` 与来源框。
- 预算控制：用 `ModelTokenProfile` 估算视觉 token（Qwen 系 `effective_patch = patch_size*merge = 32px`，尺寸对齐到 32 倍数后 `ceil(H/32)*ceil(W/32)`；Anthropic 估算另提供 `w*h/750` 近似并在文档标明是估算）。超出 `max_visual_tokens` 时先逐步缩概览图至 640px 边长，仍超预算则从最低优先级丢弃外围裁切。
- **传输字节与视觉 token 分开统计**：`transport_bytes` 是真实 JPEG 字节数之和，`estimated_visual_tokens` 是模型 patch 估算，真实调用后再用模型返回的 `usage.prompt_tokens` 覆盖账本，绝不把 JPEG 压缩率当成 token 压缩率。

### 5.3 显式坐标空间标注（防双重缩放）

| 坐标空间 | 含义 | 转换入口 |
|---|---|---|
| Canonical screen px | `Frame` 坐标空间中的像素（含 `origin_x, origin_y`） | `AffineMap.model_to_screen` 的输出 |
| Viewport CSS px | 浏览器 `page.mouse` / `mouse.wheel` 使用的 CSS 像素（Retina DPR 下与设备像素差 DPR 倍） | `CoordinateSpace.to_viewport_css`（除以 DPR）与 `PlaywrightDriver._to_css`（按 `viewport_size / frame.width` 比例映射） |
| Model image pixels | 送入模型的某一张图片自身的像素尺寸 `image_w × image_h` | `AffineMap` 内部换算 |
| Normalized 0–1000 (`norm1000`) | Qwen3-VL 默认坐标系（`x/1000 * image_w`） | `AffineMap(..., coord_mode='norm1000')` |

`PlanDecision.coord_space` 显式声明规划器给出的 `action.x, y` 属于哪一类：
- `"screen"`（默认，供本地规划器、定位器、脚本策略）：运行时**原样使用屏幕坐标**，绝不再除 1000 乘一遍宽度。
- `"overview_model"`（仅 `OpenAIJSONPlanner` 使用）：模型在概览图上按提示词约定的 0–1000 输出，运行时用 `overview_map` 映射一次到屏幕。
防回归测试 `test_explicit_screen_coords_not_rescaled_as_norm1000` 锁定此行为。

---

## 6. 定位器与预案图、程序技能三层行动门

### 6.1 DecoupledGrounder 查找顺序
1. **已验证当前候选快速路径**：对 `cands` 中 `visible & enabled` 做 `text_similarity` 排序，若第一候选相似度 ≥0.72 且与第二名分差 ≥0.14，做当前帧 ROI OCR 实时文字复核，通过即返回（零 VLM 调用）。
2. **并发局部按钮 OCR 路径（无 VLM 时同样可用）**：`cv_button_candidates`（最多前 16 个框）的 ROI 单行 OCR 与全屏稀疏 OCR 通过 `asyncio.gather` 并发执行，匹配 `target_query`（≥0.55 且满足置信优势或 ≥0.85 高分），返回**当前帧新框的点（`cid=None`）**，防止旧轨迹重绑定把新点拉回旧位置。
3. **VLM 单当前图定位**：发送当前帧一张 JPEG（模型 image-first / instruction-first 按 profile），解析官方 XML `<points x1 y1>` / JSON 数组 / `bbox_2d` 中心，再按 `AffineMap` 映射到屏幕；落点若在某个当前候选框内（优先面积最小的精确子控件）或离其中心 < `snap_px=22px`，做候选框吸附。
4. **局部中央凹二次放大**：首轮 VLM 无法解析坐标时，围绕最佳线索框扩 100px 裁切高分辨率 crop，只发这一张 crop 图定位并映射回屏幕坐标。

### 6.2 预案图（ContingencyGraph / ContingencyRuntime）
- **扁平标量 Schema**：`BranchNode` 只含标量字段与固定结构的 `guard`/`action`/`param_source` 字典，避免 `oneOf` 导致的 schema 合法率崩塌（AAPT 实证教训）。`from_dict` 兼容模型把 `guard_kind / target_text` 平铺输出的形式（在 `OpenAIJSONPlanner.compile_contingency` 中归一化）。
- **硬性本地验证器 `validate()`**（任何 LLM 编译的树必须先过本地代码验证才激活）：
  - 节点数 1..`max_nodes`、ID 唯一、禁用保留 ID `"NONE"`；
  - 守卫类型在白名单 `element_present / text_present / region_stable / modal_absent / always`；
  - `RiskClassifier` 独立复核风险：当描述或目标文字含支付/删除/发送等语义时，模型不得把 `risk` 低报成 `reversible`（报 `underdeclared_risk`）；非显式 `allow_irreversible` 下拒绝 `irreversible` 分支；高风险动作禁止 `always` 空守卫；
  - 后继指针无环、无悬空 ID、深度不超过 `max_depth+1`；
  - `cover_ms ≥ min_cover_ms`（运行时取 `max(1200ms, planner_p95*1.25 + coverage_margin_ms)`）。
  - 激活失败调用方计 `graphs_rejected`，绝不强行上线。
- **事件时路由与发射双重校验（`select_and_bind`）**：
  1. 先做零模型成本的本地唯一守卫路由（恰好一个非空守卫通过且明确，直接选；多匹配时需置信度差 ≥0.2 才破平，否则交路由器或弃权）。
  2. 调路由器返回后，计算**决策年龄** `t_after_route - t_obs`：若 `> branch.deadline_ms` 或已超过树 `cover_ms` -> 计 `suppressed_late` 返回不执行。同时要求模型自报置信与分支先验置信均 ≥ `min_guard_conf`（默认 0.45）。
  3. 再检查分支仍处于 eligible 集合、未 fired，并在**当前候选集合**上重算守卫（`suppressed_guard_recheck`）。
  4. 最后调用 `ParamSource.resolve` 在**当前追踪器**取实时坐标并做 ≤400ms 速度前瞻，绑定到 `Action`（`obs_seq` 设为最新帧号，`decision_ts_ms` 设为当前时刻）。**这就是 AAPT 未实现的 fire-time 参数绑定的工程实现。**
- **异步树刷新**：`schedule_async_refresh` 去重并发刷新任务；后台编译新树并在 `asyncio.Lock` 内检查无活跃执行链冲突且 `version` 单调递增后原子替换。所有指标计入 `contingency.stats`（`async_refreshes / async_swaps / async_refresh_aborted`）。

### 6.3 程序性技能库（`motor/skills.py`）
- 轨迹只有在 `trajectory_verified_l4_l5=True` 且 `all_step_guards_passed=True` 时才给 `success_count` 加 1；默认连续成功 2 次晋升为 `active`。
- 技能步骤存**语义锚点 `anchor_query`** 而非死像素坐标，重放时逐步经 `DecoupledGrounder` 在当前帧重定位。
- 每次重放回报 `report_execution`：只有“成功且经后置条件验证”才计成功；失败或守卫失败使 `consecutive_failures += 1`，达到 2 次立即改为 `quarantined` 并设置冷却时间，`find_active` 不再返回；支持显式 `revoke` 永久吊销与 JSON 持久化。

---

## 7. 火控守卫、风险审批与证据验证

### 7.1 PreCommitGuard 完整判据顺序
1. 当前帧缺失 -> `aborted_stale`。
2. 硬年龄上限：`now_ms - (decision_ts_ms or ref_frame.ts)` > `max_decision_age_ms`（默认 15,000ms）-> `aborted_stale`。
3. 外部新模态遮挡：若传入 `modal_regions` 且点击点不在模态区域内 -> `aborted_stale`。
4. `cid` 分支（启用 `use_candidate_rebind`）：
   - 追踪器查不到或 `visible=False/enabled=False` -> `aborted_guard`；
   - `expected_label` 与缓存标签相似度 <0.40 -> `aborted_guard`；
   - 配置了 OCR 时对**当前帧**候选框做实时 ROI OCR，文字缺失或相似度 <0.55 -> `aborted_guard`（防诱饵核心防线）；
   - 运动目标按 `c.predicted_bbox(min(400, age*0.5))` 外推位置，更新 `action.x, y` 并计 `cid_rebound=True`；
   - 非运动轨迹做运动补偿后的 patch 变化率检查（超过 `max(thr, 0.45)` 判遮挡）。
5. 裸 `x,y` 分支（无 `cid`）：
   - 将 `ref_frame` 与 `cur_frame` 都归一到 640 宽分析图；
   - 计算自观测以来的估计位移 `(dx_s, dy_s)`（`corollary.estimate_pair_shift`），把参考位置 `(x,y)` 与当前内容位置 `(x+dx_s, y+dy_s)` 各自的 160px 块对应像素比较（`region_change_pair` 双中心裁剪，允许两边偏移不同）；
   - 变化比例 ≥ `stale_threshold`（默认 `stale_patch_max_change=0.25`） -> `aborted_stale`。
   - `pixel_void_rule` 单独提供**不补偿的固定屏幕位置 5% 变化**判据，严格复刻 NightWatch `base.yaml`（`stale_px=0.05, target_half=80, pix_thresh=16`）。

### 7.2 风险分类与哈希审批令牌
- `RiskClassifier` 基于动作类型与目标文字正则做四档分级（`read_only < reversible < external_write < irreversible`）：支付/转账/永久删除/格式化/转账给等归为 `IRREVERSIBLE`；发送/提交/删除/注销等归为 `EXTERNAL_WRITE`；显式声明的 `risk` 若低于推断风险一律上调，绝不许调低。
- `ApprovalLedger` 三模式：
  - `strict`：所有 `external_write / irreversible` 必须出示有效令牌；
  - `sandbox`：仅 `origin` 前缀在白名单（默认 `127.0.0.1`, `localhost`, `file://`）内允许 `external_write`，`irreversible` 仍需人工令牌；
  - `allow`：显式全放开（仅用于隔离测试，需调用方明确设置）。
- 令牌 `ApprovalGrant` 绑定 `action.canonical_id()`（`json.dumps(to_dict(), sort_keys=True)` 的 SHA256 前 16 hex）+ `expires_ms`（默认 30s）+ 可选 `origin`；`revoked` 可撤销。
- 在线运行时 `_prepare_and_execute` 遇到需审批动作时挂起 `asyncio.Future`（默认超时 30s），推送 `approval_required` 事件与 JPEG 预览给 WebSocket / 控制台；控制台按钮调用 `POST /api/approvals/{hash}` 通过 `resolve_approval` 真正唤醒或拒绝该 Future。**超时未批准一律视为拒绝。**
- **Prompt Injection 收紧**：`injection_alert=True` 时（屏幕文本命中指令劫持特征），即使 `sandbox` 模式原本允许 `external_write`，也强制升级为需要人工审批。

### 7.3 事件驱动 Wake 与 Settle
`SettleDetector` 接收异步 `sample_fn() -> (has_new_frame, quiet_age_ms)` 与可选 `postcondition_fn() -> bool|None`：
- 动作后**尚未观察到任何外部变化**时，不立即把静默算作完成，而是先等满 `post_action_no_effect_ms`（默认 220ms）无效应窗（类似 NightWatch `no_effect_timeout_s` 的作用，防止页面还没开始响应就被当作“已稳定”提前截图）。
- 观察到外部变化后，`quiet_age` 从最后一次外部变化时间戳起算，静默满 `quiet_ms`（默认 90ms）即检查后置条件：
  - 若提供 `postcondition_fn`：返回 `True` 才以 `postcondition_and_quiet_confirmed` 结束；返回 `False/None` 时保持监视直到 `max_wait_ms`（默认 900ms），日志记录像素静但语义未就绪的时长。
  - 若无 `postcondition_fn`：返回 `quiescent=True, semantic_confirmed=False`（`reason="pixel_quiescence_only_no_postcondition"`），上层据此只给 L3 证据而非虚标 L4。

---

## 8. 模型与原生协议适配层

### 8.1 通用 OpenAI 兼容与本地 llama.cpp（`models/openai_compat.py`, `local_llama.py`）
- 流式 SSE 同时记录：
  - `first_chunk_ms`：首个 SSE data 包到达时间（可能只是空 role delta）；
  - `ttft_ms`：首个非空 `content` 可见文本 token 到达时间（更真实的可见首 token 延迟）；
  - `first_output_ms`：首个 `content` 或 `reasoning_content` token 到达时间。
- 自动兼容服务端不支持 `stream_options: {include_usage:true}` 的情况（遇 400 且消息含 `stream_options/include_usage` 自动去参重试一次）或返回非流式 JSON 的端点。
- 原生视频输入 `build_native_video_messages` 构造 llama.cpp 官方支持的 `{"type":"input_video","input_video":{"url":"data:video/mp4;base64,..."}}`（本地文件路径也可在服务端设置 `--media-path` 后用 `file://相对路径`）。`LlamaCppServer` 默认参数包含 `-b 4096 -ub 4096`（满足视频帧同批次预算要求，避免 README 指出的 ubatch 截断/报错）与 `--reasoning-budget 0`（关闭思考链生成）。
- **坐标解析器**：`parse_point_from_text` 支持官方实测的 `<points x1="785" y1="655" alt="...">`、`<point x= y=>`、带 markdown fence 的 JSON 数组 `[{"point_2d":[x,y],"label":...}]`、单 dict、`{"items":[...]}`、`bbox_2d` 中心；对 `norm1000` 模式把 >1500 的异常超界数字判为坐标尺度不匹配而非盲目钳到边缘（防错误点击）。

### 8.2 Anthropic `computer_toolset_20260801`（`models/anthropic_cu.py`）
- `AnthropicComputerCodec` 实现全部 **17 个成员**映射（包括 `hold_key → key_down + wait + key_up`、`left_click_drag`、`left_mouse_down/up`、`triple_click`、`zoom` 坐标映射）。
- 所有坐标经 `last_full_map` 换算，`zoom` 绝不修改 `last_full_map`。
- 历史管理 `apply_history_management`：
  - 常规剪枝按周期（默认每 25 轮）把超出保留窗口（默认最近 3 张）的旧截图替换为文本占位（不删 `tool_use` / `tool_result` 块本身，保持配对完整）；图片数 >20 时按强制剪枝收紧到 ≤12 张以满足严格图片尺寸/数量规则。
  - `thinking_enabled=True` 且发生剪枝时附加 `thinking: {"type":"adaptive","block_binding":{"prefix_mismatch_behavior":"drop_block"}}` 与 beta header `thinking-binding-controls-2026-08-01`；未开启 thinking 发生剪枝时从**首个被剪截图的前一条 assistant 消息**（`first_pruned_idx - 1`，因为请求该 tool_result 的 thinking 在其之前）起移除所有 `thinking/redacted_thinking` 块。
  - 消息内 `cache_control` 断点最多放置 3 个（加上工具集定义上的 1 个正好 ≤4 个），每轮滑动到最近的 `tool_result` 上。
- 批处理循环 `run_anthropic_computer_loop`：
  - 支持注入外部 `client`（便于测试和共享连接池）；
  - `before_action` 在每成员执行前与复合成员的每个原始 primitive 前调用；
  - 首个失败即停止后续执行，剩余 block 全部返回 `HALT_TEXT` 与 `is_error=True`，所有 `tool_use` 结果打包进**同一条 user 消息**，`toolset_name` 原样回传；
  - `attach_end_screenshot=True`（默认开）在批次成功后在最后一个非错误 `tool_result` 内容尾部附加最新全屏截图并更新 `last_full_map`（官方文档推荐，可省一次 screenshot 往返）。

### 8.3 OpenAI Responses `computer` 循环（`models/openai_cu.py`）
- 支持 `click/double_click/move/drag/path/keypress/type/scroll/scroll_x,scroll_y/wait/screenshot` 到内部原语的完整映射，坐标按 `last_map` 缩放。
- 遇到 `pending_safety_checks`：无 `safety_check_handler` 时立即安全终止（返回 `pending_safety_checks_require_approval`）并保证**不执行任何动作**；有回调且批准时，把回调返回项原样放入 `computer_call_output.acknowledged_safety_checks`。
- `before_action` 对每个原始动作执行前调用，失败后停止当前 `call` 的剩余动作并返回当前最新截图输出，携带 `previous_response_id` 继续，`store` 默认 `False`。

---

## 9. 并发取消与故障恢复语义

- **HTTP 流取消与同步 socket 切断**：`OpenAICompatModel.cancel_inflight()` 先同步执行 `_abort_active_response_sync()`（对底层 socket `shutdown(SHUT_RDWR)` + `close()`，微秒级完成、绝不在事件循环里等待缓冲清空），再将优雅 `aclose()` 放到后台任务里异步收尾。这样在 llama.cpp 单槽生成途中取消时，服务端在毫秒级收到 TCP 断开并释放槽位（实测优雅 `aclose()` 在 SSE 流繁忙时会卡住导致服务端继续空转 >14 分钟）。
- **双模式取消契约**：默认 `propagate_cancel=False`（保持向后兼容），外部取消与协作取消返回 `ModelResponse(cancelled=True)`；在 `propagate_cancel=True` 模式下（供 EXP E 等监控循环使用），外部 `task.cancel()` 在同步切断 socket 后**重新抛出 `asyncio.CancelledError`**（依据 `current_task().cancelling() > 0` 区分外部取消与内部异常），绝不把已取消的生成当正常动作执行。对于远程云 API，客户端取消 HTTP 流不保证服务端立即停止计费 token，因此账本分开记录 `discarded_model_ms` 与服务端 usage。
- **`CancelledError` 是 BaseException 与超时兜底**：所有清理路径（`AppState.stop_active`、`runtime.stop`、EXP E `finally`）显式捕获 `BaseException` 并配 `asyncio.wait_for` 硬超时（1.5–4s），保证 `finally` 一定走完（之前 `except Exception` 接不住 `CancelledError` 导致 `stream.stop()` 未执行、抓屏协程泄漏占用浏览器）。服务层 `_runner` 捕获外层 `CancelledError` 时把 `last_summary` 标为 `{"status":"cancelled","success":False}` 后重新抛出。
- **资源预算不变量（4GB RAM 实测教训）**：运行 `llama-server`（GGUF mmap 权重 ~1.55GB）时必须预留足够页缓存容纳权重常驻，并控制帧缓冲内存（EXP E `StreamHub(maxlen=12)` 仅 33MB 而非 442MB；模型服务单槽 `-np 1 -c 4096` 避免多槽 KV cache 膨胀）。严禁两个 `llama-server` 并发运行，否则物理内存挤压会导致内核每秒 GB 级磁盘重读 mmap 权重并触发 OOM。

---

## 10. 插件扩展点（预留接口 vs 已实现）

以下接口已定义清晰协议，方便接入外部硬件/模型，但**本机沙箱未运行对应原生 OS 后端，标注为接口预留而非已实测功能**：
- **原生 DXGI / ScreenCaptureKit / PipeWire 零拷贝侧车**：通过 `Frame.dirty_rects`、`Frame.cursor` 与 `Frame.metadata['self_scroll_delta_y']` 接口接入任何外部 Rust/C++/Swift 抓屏程序（`Frame` 已支持原生脏矩形列表与光标位置字段；`CorollaryEngine` 已识别 `self_scroll_delta_y` 精确位移旁带并做单测覆盖路径）。`MssCaptureSource` 是跨平台已实测的纯 Python 抓屏源。
- **自托管 `/v1/systemone` 决策模型**：`SystemOneRouter` 已实现官方兼容 wire format（含 `noul`/`choice`/`criteria`/`answers`），本机未下载 GGUF 决策权重运行，单测通过请求 schema 构造与模拟响应解析。
- **OpenAI Decisions 云接口**：`OpenAIDecisionsRouter` 已实现官方文档字段（含 `prompt_cache_breakpoint` 与 `prompt_cache_options`），因无付费 API Key 本机未发真实调用，schema 由单元测试断言并与官方示例核对。
- **SmolVLM2 离线视频模型**：`SmolVLMVideoRunner` 已按官方模型卡实现 `AutoModelForImageTextToText` + `apply_chat_template` MP4 `{"type":"video","path":...}` 与帧列表双回退路径。
