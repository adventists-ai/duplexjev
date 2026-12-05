# DuplexJev 全部发布记录

[← 返回 README](../README_CN.md) · [English](news.md)

- **2026-12-05** — 🤗 [**DuplexJev-27B（v2.0）**](https://huggingface.co/adventists-ai/DuplexJev-27B)：**新一代，Apache-2.0。**换成 27B 混合注意力底座，一张卡上比 32B 听得更多。与 DuplexJev-32B-Para v1.5 同口径对比：韵律（MSPB）71.3 → **91.9**，重音含义（DEBATE）90.7 → **96.0**，StressTest 85.3 → **86.7**，性别 93.0 → **98.0**；LiveKit eot-bench 300 ms 误打断英文 17.7 → **16.7%**、中文 41.0 → **35.0%**；Smart Turn v3.2 测试集 **95.1%**。配推荐系统提示能聊天、会把推理说出来（BBH 78.0，IFEval 63.0）。需要 `duplexjev-vllm>=0.5`。
- **2026-11-04** — 🤗 [**DuplexJev-4B-Para v1.4**](https://huggingface.co/adventists-ai/DuplexJev-4B-Para)：**小模型也能做好实时话轮。**用完整配比、按真实音频长度一次训完，并加入 LiveTurn 的话轮数据：Smart Turn v3.2 测试集 71.0 → **92.9**，LiveKit eot-bench 300 ms 误打断英文 25.8 → **21.8%**、中文 42.9 → **39.6%**；情绪（LISTEN 25.6 → **30.9**，ESD 中文 90.8 → **95.0**）、重音（StressPresso 80.7 → **87.6**，DEBATE 87.7 → **91.8**）和咳嗽、叹气判断也都提升。需要 `duplexjev-vllm>=0.4`；v1.3 仍可用 revision `v1.3`。
- **2026-11-03** — 🤗 [**DuplexJev-32B-Para v1.5**](https://huggingface.co/adventists-ai/DuplexJev-32B-Para)：**整段音频都听进去了。**此前所有基于 Qwen3-ASR 的 DuplexJev 都会丢掉每个 30 秒音频块末尾约 4%（编码器每秒出 6.5 个音频 token，而不是 6.25）。按真实长度重训后：话轮判断（Smart Turn 测试集 93.3 → **94.4**，中文 91.4 → **94.6**；eot-bench 英文 300 ms 误打断 20.4 → **17.7%**）、重音（StressTest 81.7 → **85.3**）、自然语音情绪（LISTEN 32.4 → **33.2**）和语音问答都有提升。需要 `duplexjev-vllm>=0.4` / `duplexjev>=0.7`（读取新的 `audio_full_length` 开关）。v1.4 仍可用 revision `v1.4`。[发布说明](../research/2026-11-full-length_zh.md)。
- **2026-10-30** — 🎙️ [**tag-tts v1.1**](../tag-tts/)：再做两轮强化学习（GRPO，DuplexJev 打分，重音用引导正样本）。重音落在标注词上 35.0 → **40.7%**，叹气 15.0 → **17.9%**，Seed-TTS 中 / 英 / 绕口令 1.27 / 1.96 / 6.24。直接替换 `llm.pt`，见 🤗 [Hugging Face](https://huggingface.co/adventists-ai/tag-tts) 和 [魔搭](https://www.modelscope.cn/models/AdventistsAI/tag-tts)。
- **2026-10-29** — 🎙️ [**tag-tts**](../tag-tts/)：**让 DuplexJev 当裁判。**用 DuplexJev-32B-Para 做奖励模型，强化学习训练 CosyVoice3-0.5B，让文本里的标签在流式合成中真正生效：笑声 62 → 100%，`<laughter>` 12 → 88%，咳嗽 42 → 79%，重音落在标注词上 28.6 → 35.0%；Seed-TTS 中 / 英错误率 1.53 / 2.58 → 1.29 / 2.02。权重（Apache-2.0）见 🤗 [Hugging Face](https://huggingface.co/adventists-ai/tag-tts) 和 [魔搭](https://www.modelscope.cn/models/AdventistsAI/tag-tts)；[`judge_tags.py`](../tag-tts/judge_tags.py) 可以用 DuplexJev 给你自己的 TTS 打分。
- **2026-10-22** — 🤗 [**DuplexJev-32B-Para v1.4**](https://huggingface.co/adventists-ai/DuplexJev-32B-Para) 和 [**DuplexJev-4B-Para v1.3**](https://huggingface.co/adventists-ai/DuplexJev-4B-Para)：**日语成为第三语言。** FLEURS 日语错误率 32B 32.7 → **11.6%**，4B 35.8 → **17.2%**；对话日语 11.1% / 13.1%（编码器上限 8.3%）。32B 还有：韩语 31.8 → 7.6%，越南语 41.7 → 14.6%，泰语 29.1 → 18.0%，阿拉伯语 27.0 → 19.4%，中文对话副语言（拖音、笑声、结巴、喘气）明显提升。旧版本仍可按 revision 使用（32B 用 `v1.3`，4B 用 `v1.2`）。[发布说明](../research/2026-10-japanese_zh.md)。
- **2026-10-15** —— 🤗 [**DuplexJev-32B-Para v1.3**](https://huggingface.co/adventists-ai/DuplexJev-32B-Para) 发布：**听重音大幅提升**。与闭源模型同一批题：StressTest **71.5 → 86.5**（Gemini 3.8 Flash 89.0、Qwen3-Omni 70.0、GPT-audio-1.5 62.5），MSPB **68.0 → 77.3**（测过的模型里最高；Qwen3-Omni 71.9），由重音判断意思 90.5 → 93.0。加上 LISTEN，六个公开副语言基准合计（1,035 题，不含训练语料）**50.2**，Gemini 3.8 Flash 47.8、Qwen3-Omni 45.0。情绪略升，性别和 Easy-Turn 约低 1 分。v1.2 仍可用 revision `v1.2` 下载；[魔搭](https://www.modelscope.cn/models/AdventistsAI/DuplexJev-32B-Para)同步。
- **2026-10-15** —— 🏆 **对比闭源旗舰，包括实时模型。** 用同一批 LISTEN 题测了 Gemini 3.8 Live、GPT-realtime-2.1 和 GPT-audio-1.5：在测过的 7 个模型里，DuplexJev-32B-Para 的 LISTEN 纯音频四项平均最高（37.3；其次 Qwen3-Omni 33.9、Gemini 3.8 Flash 33.1；两个实时模型 30.9 和 25.6）。脚本和每道题的预测在 [`benchmarks/paraling_compare`](../benchmarks/paraling_compare)。LiveKit eot-bench 补齐其余 12 种语言（零样本：DuplexJev 只训练过中英文）：300 毫秒预算下，14 种语言的误打断全部少于 Smart Turn v3.2（[§5](../README_CN.md#实时话轮检测livekit-eot-bench-与-pipecat-smart-turn)）。
- **2026-10-14** —— 🤗 [**DuplexJev-4B-Para-LiveTurn**](https://huggingface.co/adventists-ai/DuplexJev-4B-Para-LiveTurn)：把 32B-Para v1.2 的话轮配方用到 4B 上（约 10 GB）。LiveKit eot-bench 最多等 300 ms 时的误打断：英文 **25.5%**、中文 **38.8%**（4B-Para v1.1 为 46.4% / 48.5%，Smart Turn v3.2 为 35.2% / 42.9%）。重音、VoiceBench、VocalSound 比 4B-Para 低几分，通用 4B 仍是 4B-Para。[魔搭](https://www.modelscope.cn/models/AdventistsAI/DuplexJev-4B-Para-LiveTurn)同步上线。
- **2026-10-13** —— 🤗 [**DuplexJev-32B-Para v1.2**](https://huggingface.co/adventists-ai/DuplexJev-32B-Para)：新增**口音判断**（英文口音、中文方言区：4 选 1 从 39.6 → 56.0、25.7 → 48.2；是否标准普通话 46.6 → 91.3），**用户刚停顿时的话轮判断**明显变准：LiveKit [eot-bench](https://github.com/livekit/eot-bench) 上，最多等 300 ms 时的误打断从 29.8%（32B-Turn）降到 23.5%，像插件那样同时给模型助手上一句话时降到 **20.0%**（eot-bench 完整模式；Smart Turn v3.2 为 35.2%）。新版插件会自动带上这句话：`pipecat-duplexjev 0.3`、`livekit-plugins-duplexjev 0.2`、网关 `duplexjev 0.6`。[试用 API](https://api.adventists.cn/duplexjev/) 也已换成 32B-Para v1.2。v1.1 仍可用 revision `v1.1` 下载。详见[第 5 节](../README_CN.md#实时话轮检测livekit-eot-bench-与-pipecat-smart-turn)。
- **2026-10-12** —— 全部 10 个 DuplexJev 模型已上线 **[魔搭 ModelScope](https://www.modelscope.cn/organization/AdventistsAI)**（权重与 Hugging Face 一致，已逐文件核对 sha256），国内下载更快。
- **2026-10-12** —— 🤗 [**DuplexJev-32B-Para v1.1**](https://huggingface.co/adventists-ai/DuplexJev-32B-Para)：现在是总分最高的 DuplexJev 模型（92.6，32B-Turn 为 92.2），非语言声音（咳嗽 AUC 0.70 → 0.85、呼吸 0.73 → 0.81）、说话方式（69% → 82%）和重音（DEBATE 87 → 93、StressPresso 84 → 96）都明显提升。提示词和插件不变；v1.0 仍可用 revision `v1.0` 下载。
- **2026-10-10** —— 🤗 [**DuplexJev-32B-Vision**](https://huggingface.co/adventists-ai/DuplexJev-32B-Vision)（研究预览）：同一道题可以同时用上**听到的和看到的**。没见过的说话人的真实照片配他们自己的声音：64.4（只给图 50），其中开心的声音 81.7。`pip install "duplexjev[vision]>=0.5"`，或用 `duplexjev-vllm>=0.3` 通过 `vllm serve` 部署（每道题约 0.05 秒）。见[语音 + 图像一起判断](../README_CN.md#声音--画面联合判断研究预览)。
- **2026-10-10** —— 🔬 研究预览：**图像 + 语音一起判断。** DuplexJev-32B-Para 的语言模型就是 Qwen3-VL 的，视觉编码器可以直接接回去；再加一层 LoRA，它能把听到的和看到的对起来（留出的合成测试集上：重读词 vs 标红词 94.1，语气 vs 表情 93.5，声音 vs 文字说明 97.5；只给图 = 50）。真实案例见[项目主页](https://adventists-ai.github.io/duplexjev/#abilities)。
- **2026-10-10** —— 🤗 [**DuplexJev-4B-Para v1.1**](https://huggingface.co/adventists-ai/DuplexJev-4B-Para)：同一个小模型现在也能**正常聊天**（包括多轮），判断类成绩与 v1.0 基本持平（LoRA 阶段加入对话回放、按行平均损失）。v1.0 仍可用 revision `v1.0` 下载。[研究笔记](../research/2026-10-chat-replay_zh.md)。
- **2026-10-09** —— 🤗 [**DuplexJev-32B-Para**](https://huggingface.co/adventists-ai/DuplexJev-32B-Para) 和
  [**DuplexJev-4B-Para**](https://huggingface.co/adventists-ai/DuplexJev-4B-Para)：一个模型里副语言能力最全的版本。在话轮、性别、
  情绪、重音、停顿之外，还能听出**笑声、呼吸、咳嗽、叹气**（训练未见的真人语音上 AUC 0.70–0.85，之前 0.40–0.73），识别**说话方式**
  （耳语、大喊、快慢……），并像人一样粗略判断**是不是同一个人**。4B-Para 也是主语言最强的 4B（qa100 79，VoiceBench 57.8 / 41.8），
  现已成为 `duplexjev` 包（0.4）的默认模型。
- **2026-10-08** —— 🤗 [**DuplexJev-32B-Stress**](https://huggingface.co/adventists-ai/DuplexJev-32B-Stress)：在 DuplexJev-32B-Turn
  基础上**听得懂重音和停顿**。重读的是哪个词：中文留出句 92 / 英文 88；中性语音答“没有特别强调”99%；主语言、性别、情绪、话轮
  都在误差范围内持平。每种语音来源里都配了正负样本；“靠重音选意思”的题会拉低 VoiceBench，所以没有放进训练。同时发布
  🤗 [**DuplexJev-4B-Stress**](https://huggingface.co/adventists-ai/DuplexJev-4B-Stress)（重读词判断 95 / 95；VoiceBench 比 4B-Turn 低约 4 分）。
  [研究笔记](../research/2026-10-stress-understanding_zh.md)。
- **2026-10-05** —— 📄 论文已上 arXiv：[arXiv:2610.02638](https://arxiv.org/abs/2610.02638)。🤗 [**DuplexJev-32B-Turn**](https://huggingface.co/adventists-ai/DuplexJev-32B-Turn)
  和 [**DuplexJev-4B-Turn**](https://huggingface.co/adventists-ai/DuplexJev-4B-Turn) 发布：话轮升级版（连接器 + rank 16 的 LoRA，
  用公开话轮数据训练）。32B-Turn：Easy-Turn 95.3，CoDeTT 零样本 69.2 / 70.0，qa100、性别、情绪都略有提升。
  [研究笔记](../research/2026-10-turn-taking-lora_zh.md)。
- **2026-10-03** —— 🤗 [**DuplexJev-Gemma-31B**](https://huggingface.co/adventists-ai/DuplexJev-Gemma-31B) 发布，第一个非 Qwen 模型：
  Qwen3-ASR-0.6B 编码器 + 连接器 + Gemma-4-31B-it（合并了 LoRA）。vLLM 下 qa100 97、性别 94.4、情绪 90.6（尚未做话轮训练）。
  需要 [`duplexjev-vllm`](https://pypi.org/project/duplexjev-vllm/) ≥ 0.2.0。
- **2026-10-01** —— 🎧 [**在线体验和试用 API**](https://api.adventists.cn/duplexjev/)（DuplexJev-4B）以及
  [`duplexjev` 0.3](https://pypi.org/project/duplexjev/)：`duplexjev quick call.wav` 对任意音频打印一张默认判断表
  （话轮状态、该怎么做、打断/抢话、意图、情绪、性别、语言、转人工）。
- **2026-09-30** —— 🤗 [**DuplexJev-32B**](https://huggingface.co/adventists-ai/DuplexJev-32B) 发布，成为新的主推模型：
  Qwen3-ASR-0.6B 编码器 + 连接器 + Qwen3-VL-32B 的语言模型，合在一个仓库，用 vLLM 部署。总分 87.7，是目前最高的：
  qa100 90、Easy-Turn 79.1、性别 89.4、情绪 90.6；口语 VoiceBench MMSU 70.8（之前的 32B 连接器为 56–60）。DuplexJev-4B 用同一配方更新（总分 75.9 → 78.6）。连接器 checkpoint 移到了[单独的页面](connectors_zh.md)。
- **2026-09-28** —— 新开 [研究笔记](../research) 专区。第一篇：[跨层融合对语音连接器有没有用？](../research/2026-09-connector-a-vs-b_zh.md)
- **2026-09-28** —— 第一个完整模型 🤗 [DuplexJev-4B](https://huggingface.co/adventists-ai/DuplexJev-4B) 和 vLLM 插件
  [`duplexjev-vllm`](https://pypi.org/project/duplexjev-vllm/) 发布。


即将推出：开源全双工 Jev 对话流水线（2026-10-20 前后）。商用授权与托管 Speech-to-Decision API：jiejin@adventists.ai。
