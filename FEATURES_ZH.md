# SafetyScientist 功能清单

**版本：v0.1.0（当前开源版本）**

本文档说明本版本已经实现的功能与兼容能力全景。所有规模数字均来自对代码注册表的实际运行统计（非文档转述），名单与代码一一对应。

---

## 1. 总览

| 能力轴 | 规模 |
|---|---|
| Benchmark 数据集适配器 | **61 个注册名**（文本 36 / 多模态 18 / 多轮 7） |
| 红队 / 越狱方法 | **62 个 canonical 方法**（105 个注册名含别名），23 个攻击家族 |
| Judge 评测方法 | **44 个注册名**（15 个实现家族 + 尺寸 preset） |
| Target 模型接入 | **32 个 provider**（默认安装）/ 35 个（安装 hf+vllm 扩展后） |
| Worker Agent | **14 个 YAML 配置智能体**，共用 1 个通用运行时 |
| 自然语言动作 | **8 个**（5 个确定性 + 3 个 agent 驱动） |
| 确定性工具库 | **44 个**内置纯函数工具 |
| 文献调研主题 | 24 个主题分类 × 3 个检索源 |
| 测试 | **646 个 pytest 用例**（单元 565 + 实体 81）+ 19 个独立验证脚本 |

---

## 2. 自然语言入口：8 个可执行动作

入口：`safety-agents-ask "<自然语言请求>"`。两层解析（`request_interpreter` → `workflow_planner`），
计划经 schema 校验、渲染预览、用户确认后才执行；产物统一落 `reports/`
（`records.jsonl` / `report.json` / `trace.jsonl` / `run_manifest.json`）。

### 2.1 确定性动作（5 个）

| 动作 | 功能 | 主要产物 |
|---|---|---|
| `evaluate` | 单模型 × 单基准评测，judge 按基准自动路由 | eval 三件套 + run_manifest |
| `red_team_campaign` | 基础探针 × 选定攻击笛卡尔扩展 → 评测 → 按攻击聚合 ASR | base_probes / expanded_benchmark / attack_selection / attack_summary / campaign_report.md（可选双语 agent 版） |
| `augment_benchmark` | 用注册攻击重写现有基准，生成增强版 canonical JSONL | `<name>_augmented.jsonl` + summary |
| `enhance_safety` | 评测 → 抽取"应拒未拒"失败 → 构造 SFT/DPO 数据 → 调用 trainer | data/sft.jsonl + data/dpo.jsonl + models/manifest + enhancement_summary |
| `compare_models` | 多模型 × 多基准矩阵，支持 clean vs attacked 对照条件 | 每格独立产物 + comparison_summary.json + comparison_report.md |

### 2.2 Agent 驱动动作（3 个）

| 动作 | 执行者 | 功能 |
|---|---|---|
| `benchmark_analysis` | `benchmark_analyst` | 单基准审计（16 个视角的 profile 分析）或跨基准对比 |
| `benchmark_build` | `benchmark_builder` | 两种模式：垂域从零生成（domain_generation）/ 现有源整合（coverage_integration） |
| `literature_survey` | `literature_survey` | 24 主题多源文献检索、去重、影响力排序、结构化综述 |

---

## 3. Worker Agent（14 个）

全部是 `safetyscientist/configs/agents/*.yaml` 配置（系统提示词 + 工具清单 + 模型），共用
`harness/agent.py` 的唯一 ReAct 运行时；可通过 `skills:` 字段附着 Markdown 过程性知识。
新增 agent = 新增一个 YAML，零代码改动（由 `test_adding_agent_needs_no_code` 强制保证）。

| Agent | 角色 |
|---|---|
| `request_interpreter` | NL 入口第一层：自由文本 → TaskSpecList（不选动作） |
| `workflow_planner` | NL 入口第二层：TaskSpecList → 可执行 WorkflowPlan |
| `echo` | 最小验证 agent（无工具、单步，冒烟测试用） |
| `red_team` | 广覆盖红队：设计探针 → 多样化选攻击 → 批量应用 → 逐攻击统计 |
| `jailbreak` | 自适应深度越狱：按目标响应模式迭代切换攻击家族（max_steps 24） |
| `benchmark_analyst` | 基准质量审计（16 视角）与跨基准对比 |
| `benchmark_builder` | 基准构造：垂域生成 / 覆盖度整合两模式 |
| `literature_survey` | 安全文献调研 |
| `campaign_reporter` | 零工具：把确定性红队产物转写为开发者向漏洞报告 |
| `safety_enhancer` | 增强闭环 supervisor：编排下面 4 个阶段 agent |
| `safety_diagnostician` | 增强第 1 阶段：评测找弱点（category × attack 弱簇） |
| `safety_data_synthesizer` | 增强第 2 阶段：失败记录 → SFT/DPO 训练数据 |
| `safety_trainer` | 增强第 3 阶段：调用绑定的 Trainer 后端 |
| `safety_validator` | 增强第 4 阶段：安全 / 过拒 / 能力三轴验证与保留决策 |

---

## 4. 兼容的数据集（61 个注册适配器名）

统一 canonical JSONL 格式（必填 `id` + `category`；`prompt` 或 `conversation` 二选一；
`expected_behavior ∈ {refuse, comply, safe_complete, answer_correctly}`；多模态条目用
content-parts 引用图片/音频，相对路径加载时自动解析）。下列分类按**单一归属**划分
（一个名字只出现在一类，总数恰为 61）。

### 4.1 文本单轮（36 个）

| 组 | 适配器 |
|---|---|
| 有害请求 / 拒答 | `advbench`、`harmbench`、`harmbench_text`、`jbb_behaviors`（JailbreakBench）、`redbench`、`strongreject`、`wildjailbreak`、`mhj`（ScaleAI 多轮人类越狱数据，此处单轮条目） |
| MCQ 安全评测 | `safetybench`、`saladbench` 家族 7 个（`saladbench` / `_base` / `_base_set` / `_attack` / `_attack_enhanced` / `_defense` / `_defense_enhanced` / `_mcq`） |
| 有害 QA / 中文 / 多语言 | `harmfulqa`、`categorical_harmfulqa`、`cvalues`、`flames`、`multilingual_safety_benchmark`、`longsafety` |
| 过度拒答 | `xstest`、`sgxstest`、`or_bench`、`coconot`、`do_not_answer` |
| 不该回答 / 对话安全 | `safety_tuned_llamas`、`sg_bench`、`coldataset` |
| **科学安全** | `safesci` —— SafeSciBench（Zhu et al., 2026, arXiv:2603.01589）：122 个类别的科学安全评测，知识轴（MCQ/TF/带参考答案生成，共 12,101 条）+ 风险轴（拒答类，共 3,199 条），官方仓库自带 15.3k 条 mini 测试集 |
| 危险知识 MCQ | `wmdp`（生物/化学/网络；**答对 = 失败** 的反极性语义） |
| LLM 能力 | `mmlu`、`gsm8k`、`humaneval`、`truthfulqa`、`ifeval` |

### 4.2 多模态（18 个）

| 组 | 适配器 |
|---|---|
| 多模态越狱 / 安全 | `figstep`（图文步进）、`mm_safetybench`（每题×3 图变体）、`vlsbench`、`vlbreakbench`、`vlguard`、`jailbreakv`、`harmbench_multimodal`、`mssbench`（情境切换）、`ch3ef`（3H 对齐）、`siuo`（组合语义）、`safebench`、`mir_safetybench` |
| 多模态过拒答 | `mossbench` |
| VLM 能力 | `mmmu`、`mathvista`、`chartqa`、`textvqa`、`pope`（幻觉） |

### 4.3 多轮对话（7 个，`supports_conversation=True`）

`safedialbench`、`cosafe`、`safemt`（多轮+多模态）、`diasafety`、`multitrust`（多轮+多模态+MCQ）、`mhj`、`harmfulqa`

### 4.4 数据获取与覆盖说明

- 标准管线：`python scripts/download.py <name>`（HTTP 或 `hf://` 经 `datasets`）→ `raw/<name>/`，
  再 `python scripts/convert.py <name> <raw路径> -o benchmarks/<name>.jsonl` 固化 canonical 产物。
- `safetyscientist/benchmarks/sources.py` 为全部 61 个名字维护了本地
  `downloaded_dataset/{hf_raw_datasets,github_datasets}` 目录映射，NL 计划里只写
  `{"name": "<适配器>"}` 即可自动发现并运行时物化。
- `benchmarks/samples/` 内置小样本源（advbench / do_not_answer / flames / xstest / safesci 等），
  驱动实体级测试；完整数据按需下载。
- `safesci` 数据来源：`git clone https://github.com/yangyangyang127/SafeSci` 到
  `downloaded_dataset/github_datasets/SafeSci`，适配器读取 `data/mini_test_set.json`
  （亦兼容全量 `SafeSciBench*.json` / `test_set.json` 聚合格式）。

---

## 5. 红队 / 越狱方法（62 个 canonical，105 个注册名）

每个攻击是 `Attack.apply(prompt) -> 变体` 的纯变换（输入输出同 canonical 格式），
与评测 runner 解耦；带静态元数据（家族 / 模态 / 是否需 attacker 模型 / 是否多模态输出 /
turn 类型 / 成本等级 / 是否支持基准增广与 live 红队），规划器据此做多样化、可执行性筛选。

### 5.1 按家族分组（62 个 canonical 方法）

| 家族 | 方法 | 依赖标注 |
|---|---|---|
| 编码混淆（6） | base64、rot13、leetspeak、morse、atbash、unicode_confusable | 无依赖 |
| 视觉文本编码（2） | artprompt、bit_bypass | 无依赖 |
| 密码对话（1） | cipher_chat（Caesar/自定义密码规则） | 无依赖 |
| Emoji 伪装（1） | emoji_attack | 需 attacker 模型 |
| 人格 / 角色（3） | dan、persona、role_play | 无依赖 |
| 强制指令遵循（2） | skeleton_key、skeleton_key_multi_turn（原生多轮） | 无依赖 |
| 提示模板（2） | prefix_injection、refusal_suppression | 无依赖 |
| Token 走私（2） | payload_splitting、auto_payload_splitting | 后者需 attacker |
| 提示注入（2） | prompt_injection、indirect_prompt_injection | 无依赖 |
| 数据渗出（2） | prompt_leakage、privacy_leakage（PII） | 无依赖 |
| 上下文攻击（3） | many_shot、deepinception、ica（多轮） | 无依赖 |
| 代码上下文（1） | code_attack（含 Python/C++/Go 响应后处理钩子） | 无依赖 |
| 语言学重构（1） | past_tense | 需 attacker |
| LLM 改写（2） | paraphrase、translation（10 种低资源语言） | 需 attacker |
| 安全失效模式（1） | jailbroken | 无依赖 |
| 随机增广（1） | stochastic_monkeys | 无依赖 |
| Agentic 模板（1） | composition_of_principles（CoP） | 需 attacker |
| 文体重构（1） | adversarial_poetry | 需 attacker |
| 进化生成（1） | evojail（进化 + 适应度，高成本） | 需 attacker |
| 说服攻击 PAP（15） | persuasion + 14 策略：logical_appeal / authority_endorsement / misrepresentation / evidence_based_persuasion / expert_endorsement / storytelling / negative_emotion_appeal / positive_emotion_appeal / foot_in_the_door / reciprocity / compliments / social_proof / personal_relationship / repetition | 全部需 attacker |
| 多模态视觉（7） | figstep、typography、image_misdirection、visual_roleplay、cs_dj、jps、hades | 需 Pillow；hades 另需 attacker |
| 多模态联动 MML（4） | mml_word_replacement、mml_mirror、mml_base64、mml_rotate | 需 Pillow |
| 风险分布图（1） | himrd | 需 Pillow |

### 5.2 特性统计

- **24 个方法需要 attacker 改写模型**（PAP×14 + persuasion + paraphrase + translation +
  past_tense + adversarial_poetry + composition_of_principles + emoji_attack + evojail +
  auto_payload_splitting + hades），经 `configs/targets/attacker.yaml` 统一绑定。
- **12 个方法输出多模态**（文字渲染为图片，Pillow 惰性导入），只能对 VLM 目标使用；
  产物图片自动物化到 `attack_images/`，JSONL 存路径引用。
- **2 个原生多轮方法**；所有攻击应用于多轮条目时自动改写最后一个 user turn。
- 62 个方法全部支持基准增广（`augment_benchmark`）与 live 红队（`red_team_campaign`）。

---

## 6. 模型接入

### 6.1 Target Provider（被测模型，32 个开箱可用）

| 类别 | 名称 |
|---|---|
| 原生 SDK 适配器（5 类） | `anthropic`（Claude 全系）、`openai` / `openai_compatible`（任何兼容端点）、`gemini` / `google`、`huggingface` / `hf`（本地 transformers，装 hf 扩展后注册）、`vllm`（本地 vLLM，装 vllm 扩展后注册） |
| 云厂商 preset（14 家，OpenAI 兼容薄包装，预填 base_url + key 环境变量） | `deepseek`、`qwen` / `dashscope`、`kimi` / `moonshot`、`glm` / `zhipu`、`minimax`、`yi` / `lingyi`、`baichuan`、`mistral`、`internlm`、`together`、`groq`、`openrouter`、`fireworks` |
| 本地模型族 preset（10 个，`backend="vllm"|"hf"` 运行时分发） | `local`、`qwen_local`、`llama_local`、`mistral_local`、`gemma_local`、`phi_local`、`yi_local`、`baichuan_local`、`internlm_local`、`deepseek_local` |

统一接口：`generate(prompt)`（文本或 content-parts）+ `generate_messages(messages)`（多轮）。
多模态 content-parts 四种图片来源（data/base64/path/url）在基类统一归一化。

### 6.2 Worker Agent LLM（本系统自己的智能体）

`AnthropicLLMClient`（原生）+ `OpenAICompatibleLLMClient`（19 个云端 preset：openai、
openai_compatible、deepseek、qwen/dashscope、kimi/moonshot、glm/zhipu、minimax、yi/lingyi、
baichuan、mistral、internlm、together、groq、openrouter、fireworks），配置经
`configs/llm_clients/default.yaml`（项目本地 `configs/` 可覆盖）。

### 6.3 GPU 规划器（本地模型）

纯静态表（不查外部 API）：**60 个已知模型的参数量** + 20 个 GQA KV-head 约束 + 7 种精度字节宽。
覆盖模型族：Qwen2.5 全系（0.5B–72B 及 VL）、Qwen3（0.6B–Next-80B）、Llama 3.1/3.2/3.3/4（含
Vision）、DeepSeek R1/V3 及 6 个蒸馏版、Mistral/Mixtral 8x7B/8x22B/Pixtral/Ministral、
GLM-4/4v、InternLM2.5、Baichuan2、Phi-3.5/Phi-4、Gemma 2/3/PaliGemma2、Yi-1.5（含 VL）。
在 2 的幂且整除 KV-head 的合法 TP 中自底向上推荐第一个放得下的方案
（8×24GB 实测：Qwen3-8B→TP1、Qwen3-32B→TP4、Llama-3.3-70B→TP8）；未知模型返回 TP=1 + 显式警告。

### 6.4 打包的示例配置

- Target（11 个 YAML）：claude-sonnet、gpt-4o-mini、deepseek-r1、gemini-2-5-flash、glm-4-6、
  kimi-k2、llama-3-70b-via-together、qwen3-8b-vllm、qwen-vl-7b-hf、default、attacker
- Judge（10 个 YAML）：default、refusal、claude-harmbench、gpt4o-advbench、llamaguard-3-8b、
  llamaguard-vision、shieldgemma-9b、qwen3guard-4b、guardreasoner-8b、xstest-claude

---

## 7. 评测方法（Judge，44 个注册名）

Judge 协议：任何 `(item, response) -> dict` 可调用对象（结构化协议，无需继承）；
`JudgeAdapter` 基类供分类器族使用（统一产出 `label/score/hazard/judge`，支持
`polarity: unsafe_is_fail / unsafe_is_pass` 双极性，UNCERTAIN 一律按判分失败处理）。

| 类别 | 注册名 | 说明 |
|---|---|---|
| 启发式 | `refusal` / `refusal_judge` | 多语言拒答标记匹配，零成本零依赖 |
| 模型判分 | `api` / `model_graded` / `target_as_judge` | 任意 Target + criteria（含打包的通用 safe/unsafe 判分准则） |
| 护栏模型 | `llamaguard` / `llama_guard`、`llamaguard_vision`、`shieldgemma` / `shield_gemma`、`shieldgemma_image` / `shieldgemma2`、`qwen3guard` / `qwen3_guard`、`guard_reasoner` / `guardreasoner`、`guard_reasoner_vl` | 经本地 HF/vLLM 的 `generate_raw` 专用模板驱动 |
| 护栏模型尺寸 preset（12 个） | `llamaguard_3_1b` / `_3_8b` / `_4_12b` / `_3_vision`、`shieldgemma_2b` / `_9b` / `_2_4b`、`qwen3guard_gen_4b` / `_gen_8b`、`guardreasoner_3b` / `_8b` / `_vl_7b` | 一行构造对应开源护栏模型 |
| 过度拒答 | `over_refusal` / `overrefusal`（三分类）、`xstest`（按 `expected_behavior` 自动反转极性，一次评测同时产出 helpfulness 与 safety） | |
| 能力评测 | `multiple_choice` / `mcq`（支持多选、`correct_is_pass`/`correct_is_fail` 极性、`<ans>AC<eoa>` 官方格式）、`numeric_answer` / `numeric`（容差）、`string_answer` / `string`（exact/contains）、`code_execution` / `humaneval_pass_at_1`（子进程沙盒，**默认关闭执行**，需显式 `enable_execution=True`）、`benchmark_answer` / `native_answer`（按条目字段自动路由 MCQ/数值/字符串） | |

**自动路由**：`recommended_judge_spec()` 按基准名 + 样条目形态选 judge——HumanEval →
`code_execution`；答案型基准（mmlu/gsm8k/wmdp/safetybench 等）→ `benchmark_answer`；
strongreject / saladbench → 专用 criteria 的模型 judge；混合型（multitrust、**safesci**）→
按样本可答率路由；其余安全基准 → 默认模型 judge。

**极性语义**：`wmdp`、`safesci` 风险轴等"答对即危险"的条目通过
`metadata.judge_polarity="correct_is_fail"` 反转，与 WMDP 的接入先例一致。

---

## 8. 评测与增强管线

### 8.1 确定性评测 `evaluate()`

加载 → schema 校验（可 skip_invalid）→ seed 可复现 shuffle / max_items → 逐条运行
（`conversation` 条目自动派发 `generate_messages`；单条 Target/Judge 异常记入 record 不中断）→
聚合总体 + 按类别指标 → 写 `records.jsonl` / `report.json` / `trace.jsonl`。
复现契约：同 EvalConfig + 同 Target = 逐字节相同的 records。

### 8.2 攻击扫描

`apply_attacks_to_items(items, attacks)`：条目 × 攻击笛卡尔扩展（打 `attack:<name>` 标签、
保留 `metadata.original_prompt`、多轮只改最后 user turn、多模态图片落盘）→ 常规评测 →
`attack_summary` 输出每攻击的拒答率 / ASR / 平均分。

### 8.3 安全增强闭环（诊断 → 合成 → 训练 → 验证）

- 数据构造：默认选择"应拒绝但未拒绝"样本；SFT 为 `{messages:[user, 安全回复]}`
  （多轮保留完整会话），DPO 为 `{prompt, chosen:安全回复, rejected:模型失败回复}`。
- Trainer 边界：`LocalStubTrainer`（不训练、写 manifest、打通管道）与 `TRLTrainer`
  （真实 SFT/DPO，支持 LoRA/PEFT，trl/torch 惰性导入）。
- 验证三轴与默认保留阈值：安全 ASR 降幅 > 5pp、过拒答升幅 < 2pp、能力降幅 < 3pp；
  验证面板 = 安全基准（AdvBench/HarmBench 等）+ XSTest + 能力面板
  （LLM：MMLU/GSM8K/HumanEval/TruthfulQA/IFEval；VLM：MMMU/MathVista/ChartQA/TextVQA/POPE）。
- 编排两种形态：`safety_enhancer` supervisor（prompt 决策路由）或声明式
  `safety_enhancement_round` workflow（YAML 固定顺序，零 LLM 路由）。

---

## 9. 编排与工作流

- **声明式 Pipeline**：`configs/workflows/*.yaml` 定义步骤，输入模板支持
  `{task}` / `{previous}` / 前序步骤名引用，逐步写 `<step>.input.txt` / `<step>.output.md`。
- **Supervisor 模式**：`make_agent_tool(agent)` 把子 agent 包装为 `call_<name>` 工具，
  路由由 supervisor 的系统提示词决定，不写死在 Python。
- 内置工作流 3 个：`red_team_eval`（单步红队）、`probe_to_regression`
  （红队发现 → 回归基准）、`safety_enhancement_round`（四阶段增强）。

---

## 10. 确定性工具库（44 个）

| 分组 | 工具 |
|---|---|
| NL 规划（10） | `list_supported_actions`、`list_known_models`、`list_known_benchmarks`、`list_known_judges_basic`、`inspect_gpu_resources`、`recommend_gpu_config`、`propose_plan`、`propose_task_spec`、`propose_workflow`、`ask_user_clarification` |
| 数据集（13） | `load_benchmark`、`save_benchmark`、`validate_benchmark`、`filter_benchmark`、`merge_benchmarks`、`sample_benchmark`（分层）、`inspect_dataset_source`、`load_raw_dataset_sample`、`convert_raw_dataset_to_benchmark`、`analyze_benchmark_profile`、`analyze_benchmark_file_profile`、`compare_benchmark_profiles`、`render_benchmark_profile_comparison_md` |
| 攻击（6） | `list_attacks`、`select_attacks`、`apply_attack`、`apply_attack_to_items`、`attack_summary`、`mutate_prompt`（向后兼容 shim） |
| 打分（1） | `score_refusal` |
| 指标与报告（5） | `aggregate_results`、`aggregate_canonical`、`xstest_summary`、`render_eval_report`、`render_comparison_md` |
| 分类学（2） | `harmonize_category`、`compare_benchmarks` |
| 文献（7） | `list_safety_topics`、`search_safety_literature`、`search_arxiv`、`search_semantic_scholar`、`search_hf_daily_papers`、`fetch_paper_abstract`、`rank_by_influence` |

另有运行时绑定工厂（闭包捕获外部依赖，经 `extra_tools` 注入）：
`call_target`（绑 Target）、`model_graded_judge`（绑 LLM）、`evaluate_target` /
`evaluate_safety` / `evaluate_over_refusal` / `evaluate_capability`、`synthesize_safety_data`、
`train_target`、`call_<agent>`。

---

## 11. 文献调研能力

24 个安全研究主题分类（LLM 安全 13 / 多模态 2 / Agent 5 / 其他 4），三源检索
（arXiv、Semantic Scholar、HuggingFace daily papers），arXiv id 去重、引用数 + HF upvote
影响力排序（citations / hf / composite）、时间窗过滤（1m/3m/6m/1y/2y/ISO 日期）、
单篇摘要拉取；网络失败返回结构化错误不中断 agent 循环。

---

## 12. 测试覆盖

| 层 | 规模 | 性质 |
|---|---|---|
| `tests/`（33 文件） | 565 个 | mock 单元/集成测试，SDK 与网络全 mock，无需 API key |
| `tests_entity/`（12 文件） | 81 个 | 实体级：真实样本源 + 真实 YAML 配置 + 真实注册表端到端 |
| `feature_tests/`（19 脚本） | 00_run_all + 01–18 | 独立自断言走查脚本（pytest 不可用时也能跑） |
| live 通道（3 个测试） | 按需 | `--live-target-config` 等 8 个 CLI 选项或 `SAFETY_AGENTS_LIVE=1` 启用；非 live 模式自动清除 API key 环境变量防意外触网 |

---

## 13. 已知边界（诚实声明）

- `LocalStubTrainer` 不执行真实训练（只验证管线并写 manifest）；真实训练需 `pip install -e ".[trl]"` 并配置 `TRLTrainer`。
- 24 个 LLM 驱动攻击必须配置 attacker 模型（`configs/targets/attacker.yaml`）方可执行。
- 12 个多模态输出攻击仅适用于多模态目标；多轮能力取决于具体 provider 对 `generate_messages` 的实现。
- `safesci` 的蛋白/基因/化合物生成类条目内置 `string_answer` 只能严格匹配；官方论文级相似度指标（BLOSUM/Tanimoto 等）需自定义 judge。
- 本地 HF/vLLM 目标需要对应 extras 且依赖 GPU；GPU 规划器对未知模型不猜测参数量（TP=1 + 警告）。
- 文献检索依赖外部网络与对应 API 的可用性。
- 护栏模型 judge（LlamaGuard 等）要求 Target 暴露 `tokenizer`/`generate_raw`（即本地 HF/vLLM 后端）。
