# 多模态与 Computer Use 模型核查速查（核查日期：2026-12-27）

> 本表中的“已核实”均指 2026-12-27 通过厂商官方文档、官方博客、arXiv 摘要页或 GitHub Release 逐项核对，而非依赖训练记忆。详细证据与链接见 `docs/RESEARCH_ZH.md` 第 4 章。

## 1. 已核实的官方模型与工具协议

| 家族 | 已核实模型/标识 | 关键事实（2026-12-27） | 本仓库支持 |
|---|---|---|---|
| Anthropic | `claude-opus-5-5`（2026-11-24 GA）、`claude-sonnet-5-5`、`claude-fable-5-1`、`claude-haiku-4-5-20251001` | 最新 computer use 工具为 **`computer_toolset_20260801`**，成员共 **17 个**：`screenshot`、`zoom`、`left_click`、`right_click`、`middle_click`、`double_click`、`triple_click`、`left_click_drag`、`mouse_move`、`left_mouse_down`、`left_mouse_up`、`cursor_position`、`scroll`、`type`、`key`、`hold_key`、`wait`；`display_number` 在工具集版本里改用 `display` 配置对象；历史截图像素尺寸被严格约束（2560×1440 上限、图片数上限）；thinking 开启时历史剪枝需配 `thinking-binding-controls-2026-08-01` 或关闭 thinking 并裁剪前缀 thinking 块。 | `models/anthropic_cu.py`（完整 17 成员映射、zoom、halt、缓存断点、剪枝） |
| OpenAI | Responses API `computer` 工具（computer-use 兼容模型见 `docs/RESEARCH_ZH.md`） | 工具类型为 `{"type":"computer"}`，消息返回 `computer_call`，回传 `computer_call_output` + `acknowledged_safety_checks`；`pending_safety_checks` 官方要求显式确认后才执行后续动作；`store=False` 无状态回放需回传完整 input item 链（带 `previous_response_id` 时回传增量）。 | `models/openai_cu.py`（完整动作映射 + safety check 拒绝/确认流程） |
| OpenAI Decisions API | `POST /v1/decisions`（2026-09-29 DevDay 公测） | 同步多模态分类/评分/守卫判断专用低延迟接口（不走自回归文本生成）；`input` 数组放静态内容并可打 `prompt_cache_breakpoint`，动态问题与证据放 `questions` 数组（`type: choice / score / noul` 布尔概率），决策专用选择含 `NONE` 弃权。文档明确支持图片作为输入证据。 | `cognition/router.py` `OpenAIDecisionsRouter`（格式实现，未实测云端调用） |
| TypeSafe AI | **System One** 开放权重决策模型 + `POST /v1/systemone` | 非自回归单前向决策模型（官方宣称视觉请求 ~380ms 级端到端延迟），接口字段 `state`（文本/字典）+ `images`（base64 / URL）+ `questions` 字典；问题类型 `choice`（带 `criteria` 标签列表）与 `noul`（是非）。已接入 `llama.cpp` `/v1/systemone`，官方推荐选项名为 **`NONE`** 用于弃权。 | `cognition/router.py` `SystemOneRouter`（格式实现 + 单测） |
| Qwen | **Qwen3.5** 与 **Qwen3.6**、**Qwen3-VL**（Instruct / Thinking / Flash） | Qwen3-VL 官方推荐图像在前、文本在后的消息顺序以最大化前缀缓存复用；默认坐标为相对 **0–1000** 归一化（点用 `<points x1="..." y1="..." alt="...">`，bbox 用 JSON `bbox_2d`）；本地 llama.cpp 原生视频输入为 `{"type":"input_video","input_video":{"url":"data:video/mp4;base64,..."}}`，建议 ubatch ≥2048（本地实测默认 ubatch 与 `--video-fps` 协同可用）。llama.cpp b13732 启动时会提示 Qwen-VL grounding 建议 `--image-min-tokens 1024` 以提升细粒度定位精度（本机 CPU 为控制延迟未开启）。 | `config.py` `qwen_vl` profile、`OpenAICompatModel`、`parse_point_from_text` |
| 视频理解小模型 | **SmolVLM2-256M / 500M / 2.2B-Video-Instruct**（HuggingFaceTB） | transformers `AutoModelForImageTextToText` + `apply_chat_template` 支持 `{"type":"video","path":"...mp4"}` 或帧列表，配 `num_frames` 控制采样帧数。 | `models/smolvlm_video.py` 离线封装（未进正式全量对比） |

## 2. 本地实际运行过的模型（本沙箱实测）

| 模型 / 运行时 | 文件 / 构建 | 用途 | 实测限制 |
|---|---|---|---|
| `Qwen3-VL-2B-Instruct-Q4_K_M.gguf` + `mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf` | 共约 1.55GB（GGUF） | EXP B/C/E 的真实 VLM 调用（纯 CPU，llama.cpp `b13732` commit `c75707e2f`） | 2B 小模型在细粒度 UI 文字识别上能力有限。本地 4GB RAM、0 swap 机器上必须给模型推理留足页缓存（单槽 `-np 1 -c 4096`），避免多槽 KV cache 与浏览器把 mmap 权重挤出物理内存引发每秒 GB 级换页 |
| `SmolVLM2` 适配器 | 接口代码 | 代码就绪 | 未下载权重跑全量（避免挤占 4GB RAM 导致 OOM） |
