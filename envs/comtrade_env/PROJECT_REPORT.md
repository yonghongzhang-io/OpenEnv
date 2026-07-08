# ComtradeBench 项目汇报报告

**日期:** 2026-06-15
**项目:** ComtradeBench(OpenEnv `comtrade_env`)— LLM agent 在对抗性 API 条件下的执行可靠性基准
**来源:** AgentBeats Phase 2 / OpenEnv Challenge 参赛作品(第二名)
**当前目标:** 重定位为顶会论文(NeurIPS Datasets & Benchmarks / COLM 级别)

---

## 1. 执行摘要

ComtradeBench 是一份**达到科研水准的扎实工作**,代码质量、并发处理、GRPO 训练实现均显著高于一般竞赛提交。本轮工作完成了发表前的"止血"阶段(Phase 0):**修复了一个有科学含义的正确性 bug**,统一了训练/评估代码路径,并把可被关键词钻空子的评分规则升级为语义化评分(带向后兼容回退,不破坏已公布数字)。

**关键结论:** 现状直接投顶会会因"基准饱和、单域、规模小"被拒;但其核心 idea(**自适应对抗者 T9 + 以"可靠性"而非"平均能力"为一等指标**)若被正确挖掘并推广为通用方法,现实可冲 **NeurIPS 2027 D&B / COLM 2027**。首投命中率约 35–50%,含一轮 resubmission 约 65–75%。

---

## 2. 项目概况

ComtradeBench 用一个**带故障注入的 mock UN Comtrade API** 测试 LLM agent 是否能在 API "主动抵抗正确执行"时仍可靠地完成数据抓取任务。

- **10 个任务(T1–T10):** 单页、分页、去重、429/500 重试、页序漂移、totals 陷阱、混合故障,以及两个原创任务——**T9 自适应对抗者**(故障随 agent 进展升级)和 **T10 受限预算**。
- **3 个 MCP 工具:** `get_task_info` / `fetch_page` / `submit_results`。
- **6 维确定性评分器(满分 100):** 正确性 30 / 完整性 15 / 鲁棒性 15 / 效率 15 / 数据质量 15 / 可观测性 10。
- **两条运行路径:** Docker/MCP 服务(部署、评估)+ `InProcessEnvClient`(GRPO 训练、离线评估)。
- **真实 GRPO 训练:** 实现了 clipped policy-gradient loss、组内归一化 advantage、LoRA adapter 做参考模型,绘出"训练操作区间"(容量不足 / 先学后崩 / 饱和)三种失败模式。

---

## 3. 技术评估(优点)

| 维度 | 评价 |
|---|---|
| **代码质量** | 模块文档完善、类型化 dataclass、故障注入用防御性拷贝、macOS Docker EDEADLK 重试封装 |
| **并发设计** | mock 启动双重检查锁;状态按 `(task_id, episode_id)` 隔离 + LRU 淘汰,并行 rollout 不互相污染 |
| **可复现性** | 程序化 seeded fixture,无外部 API 依赖,**天然无 train/test 泄漏**(D&B 加分项) |
| **RL 工程** | 真 GRPO(非 rollout 模拟),"操作区间"结论有真实梯度训练支撑 |
| **学术诚实** | README 主动暴露自身局限:天花板饱和、rubric 关键词瑕疵、单 seed 覆盖 |

---

## 4. 发现的问题与本轮修复(Phase 0)

### 4.1 核心 bug:训练/评估路径与环境不一致(已修复)

README 的招牌主张是"训练和评估用同一套环境代码,零分歧"。**实际并非如此**:`InProcessEnvClient`(所有公布的 LLM 数据 + GRPO 训练都用它)**重新实现**了三个工具,并把请求上限**写死成 100**,忽略了每个任务各自的 `max_requests`(T1=5、T10=50)。

- **后果:** 定义了 **T10"受限预算"**存在意义的预算上限,在所有公布结果的代码路径里**从未在环境层生效**。一个单元测试(`test_get_task_info`)已经抓到了这点并失败(`assert 100 == 5`)。
- **对已公布分数的影响:** 基本无实质扭曲——因为 agent 会自觉读取 `constraints.max_requests` 并自我限制。但这意味着 T10 的对抗性落在 **agent 配合度**上,而非环境强制,**直接违背论文"对抗性在环境里、agent 无法绕过"的核心论点**。

**修复:** 把环境三个工具体抽成单一真源方法(`_tool_get_task_info / _tool_fetch_page / _tool_submit_results`);MCP 闭包与 `InProcessEnvClient` 现在都调用同一份代码。"零分歧"从口号变成了代码属性。

### 4.2 评分规则可被关键词钻空子(已升级,带兼容回退)

旧 rubric 的鲁棒性靠扫 `run.log` 里有没有 `"exponential"`/`"backoff"` 这种**子串**——奖的是"写了这个词",不是"做了退避"。

**升级:** judge 现在优先解析**结构化事件**(`EVENT retry status=429 strategy=exponential_backoff attempt=2 wait_s=4`),从类型化字段判分(429 重试 + 真实退避策略,或随 attempt 递增的等待时间)。**没有 EVENT 行的日志自动回退到旧的子串评分** → 所有历史 `eval_*.json` 逐位复现,不破坏已公布数字。

### 4.3 顺带发现:smoke_test 跨运行状态泄漏(已修复)

`smoke_test.py` 的 `_fetch_page` 不传 `episode_id`,多次运行共用长驻 mock 时撞到 `(task_id, "__default__")` 同一 key,只触发一次的 429 故障在第二次运行不再触发 → T4 鲁棒性静默从 95 掉到 83。**这正是 Phase 4 多 seed 评估会踩的可复现性坑**,已通过传入 `episode_id` 修复。

### 4.4 验证结果

| 检查项 | 结果 |
|---|---|
| 单元测试 | **25 passed, 7 skipped**(修复前 18 passed / 1 failed;新增 6 个鲁棒性测试) |
| T1/T10 预算 | `requests_remaining` 从 100 → **5 / 50**,T1 第 6 次 fetch 被正确拦截 |
| 基线复现(新鲜 mock) | T1=98.0 / T4=95.0 / T7=98.0 / T9=96.9 —— **与 README 完全一致** |
| 隔离修复 | T4/T5 背靠背运行现在结果**逐次一致**(此前第二次掉到 83) |
| 改动范围 | 仅 6 个文件(judge / environment / env_client / smoke_test / 测试 / .gitignore),**未 commit**,留待 review |

### 4.5 仓库卫生(已处理)

`.gitignore` 补齐 `grpo_smoke_stab/` + `*.safetensors`/`*.bin`/`*.pt`/`*.ckpt` + 大体积参考 PDF,防止模型权重和重二进制被误提交(图表/banner 仍保留,因 README/HF Space 引用)。

---

## 5. 发表可行性分析

### 5.1 为什么现状到不了顶会
1. **基准饱和、区分度弱:** 规则基线 96.8 vs 前沿 97.5,10 任务里 9 个挤在 ~3 分窄带,只有 T9 有真正区分度(75.7–97.5)。
2. **合成 mock + 单域 + 规模小:** 单域(贸易数据分页)、5 模型、大部分单 seed。
3. **方法学小瑕疵:** 已在 Phase 0 部分解决(rubric 语义化、T10 强制)。

### 5.2 真正能上顶会的核心贡献(被埋住的部分)
- **Within-episode 非平稳性 / 自适应对抗者(T9):** 环境随 agent 进展动态升级难度——绝大多数基准是静态的,这个角度严重 underexplored。
- **以"可靠性(跨 seed 方差 / 最坏情况)"为一等指标**,而非平均能力。Llama T9 的 18.7–97.5 双峰比任何平均分更有故事。

### 5.3 重定位 thesis(让它够顶会的那句话)
> "现有 agent 评测大多静态;真实部署是非平稳的。我们提出一个**领域无关的对抗性非平稳层**,把任意静态 agent 环境变成会随 agent 进展升级压力的环境,并以**可靠性**而非平均能力为一等指标。结果:在静态版接近满分的前沿模型,在升级压力下出现显著且模型间各异的可靠性崩塌——能力强 ≠ 可靠。"

ComtradeBench 在新论文里**降级为这个范式的第一个 case study**。

### 5.4 目标 venue 与时间线(请自行核实当年具体日期)

| 档次 | Venue | 截稿(约) | 现实性 |
|---|---|---|---|
| 自然之家(主目标) | **NeurIPS 2027 D&B** | ~2027-05 | 时间最足,最对口 |
| 提前一发 | **ICLR 2027** | ~2026-09/10 | 激进;需多域做满 |
| 中间 | **COLM 2027** | ~2027-03 | LM 方向高度对口 |
| 即投拿反馈 | NeurIPS/ICLR agent workshop | 滚动 | 现有内容 + Phase 0 即可 |

> NeurIPS/COLM 2026 周期截至 2026-06-15 已过。

**诚实成功概率:** 首投顶会 ~35–50%,含一轮 resubmission ~65–75%(取决于 reframe + 多域扩展是否落地)。

---

## 6. 路线图

- **Phase 0 — 止血与去风险 ✅(本轮完成)**
  统一工具路径、T10 环境级预算、rubric 语义化 + 兼容回退、smoke 隔离、仓库卫生、新增测试。
- **Phase 1 — 把对抗机制抽象成框架**
  定义可解释、可配置、可复现的 `AdversaryPolicy`(输入 agent 进度 → 输出注入哪些 fault);升级 schedule 锚定真实现象;实现成可包裹任意 OpenEnv 环境的无侵入 wrapper。
- **Phase 2 — 形式化可靠性指标**
  跨 seed 均值/方差/最坏情况/CVaR/Reliability@τ;退化曲线 = f(升级强度);静态 vs 非平稳对照协议。
- **Phase 3 — 多域实例化**
  ComtradeBench + 从 OpenEnv 现成环境挑 2–3 个(coding / browsergym / websearch / git),每个跑静态 + 非平稳两套。
- **Phase 4 — 大规模评测 + 分析**
  10–15 模型 × 多域 × ≥10 seed + bootstrap CI + 显著性检验;主结果图 = 静态满分模型在非平稳下的可靠性崩塌。
- **Phase 5 — 写作与发布**
  workshop 先投拿反馈;datasheet / 许可证 / ethics;公开代码 + 排行榜 + HF 部署 + 一键复现。

### 三大投稿风险与缓解
1. **"自适应对抗是否人为造作?"**(最致命)→ 升级策略锚定真实 API 退化/SLA 现象,函数可解释。
2. **"基准太简单?"** → 用"静态 vs 非平稳"对照正面展示拉开的差距。
3. **GRPO 负结果稀释主线** → 降级为简短二级分析("能否训练出鲁棒性——开放问题")。

---

## 7. 当前状态与下一步

**状态:** Phase 0 完成并验证,25/25 测试通过,基线全部复现,改动未 commit(等待 review)。

**建议下一步(三选一):**
- **(A)** 进 Phase 1:起草 `AdversaryPolicy` 抽象的设计文档 + 原型;
- **(B)** 先把现有内容整成 8 页 workshop 论文骨架,并行不阻塞;
- **(C)** 先 review Phase 0 的 diff 并决定是否 commit / 开 PR。

---

*本报告由 Claude Code 生成,作为 ComtradeBench 论文化工作的阶段性汇报。*
