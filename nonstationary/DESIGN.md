# 非平稳对抗层(Adversary Policy)— 设计文档

**状态:** Phase 1 草案 · 2026-06-15
**目标:** 把 ComtradeBench 的 T9"自适应对抗者"从单环境硬编码,抽象成一个**领域无关、可复现、可解释**的层,能包裹任意 agent 环境,作为论文的核心引擎。
**最终归属:** 现放在 `OpenEnv/nonstationary/`(独立于任何 env,标志其领域无关性)。Phase 3 会把它套到 coding / browsergym / websearch 等环境上。

---

## 1. 一句话定位

> 现有 agent 评测大多是**静态**的;真实部署是**非平稳**的。本层把任意静态 agent 环境变成"压力随 agent 进展升级"的环境,并以**可靠性**(跨 seed 方差 / 最坏情况)而非平均能力为一等指标来度量。

T9 是这个 idea 的第一个、写死在 mock service 里的实例。本层把它解耦成三块可独立替换的部件。

---

## 2. 核心抽象(三层解耦)

关键设计原则:**把"何时升级、升级多少"(领域无关)与"在本领域里一个故障长什么样"(领域相关)彻底分开。** 这是整个框架可迁移的前提。

```
        agent ⇄ environment 的交互边界
                     │
   ┌─────────────────▼──────────────────┐
   │ AdversarialWrapper                  │  ← 追踪进度,串起下面三者
   │   1. 读 AgentProgress(领域无关)    │
   │   2. policy.perturb() → Perturbation│  ← 领域无关的"意图"
   │   3. adapter.realize(...)           │  ← 领域相关的"实现"
   └─────────────────┬──────────────────┘
                     ▼
         被扰动后的 observation / fault
```

| 部件 | 职责 | 领域无关? | 例子 |
|---|---|:---:|---|
| **`AdversaryPolicy`** | 根据 agent 进度,决定下一步注入什么**意图**(故障/观测污染/预算收紧/延迟),输出一个 `Perturbation` | ✅ 是 | `EscalatingAdversary` |
| **`Schedule`** | 把进度映射成 0–1 的**强度**(非平稳的"形状") | ✅ 是 | `Linear` / `Step` / `Plateau` |
| **`EnvironmentAdapter`** | 把领域无关的 `Perturbation` **落地**成本环境里的具体效果 | ❌ 否 | `ComtradeAdapter`(429、重复行、totals 行) |

### 2.1 数据契约

```python
@dataclass
class AgentProgress:        # 喂给 policy 的领域无关进度快照
    step: int               # 第几次交互
    successes: int          # 迄今"有产出"的动作数(驱动升级)
    failures: int
    budget_used: int
    budget_total: int
    extra: dict             # 不透明的领域提示(policy 可忽略)

@dataclass
class Perturbation:         # policy 的输出 = 领域无关的"意图"
    fault: str | None       # "transient_error" | None
    fault_params: dict      # {"status": 429}
    corrupt: str | None     # "duplicate" | "reorder" | "noise" | "drop" | None
    corrupt_params: dict    # {"rate": 0.2}
    budget_delta: int       # 收紧(负)/放松(正)剩余预算
    latency_s: float        # 注入延迟
    intensity: float        # 当前升级强度 0–1(写进 trace,供可靠性指标用)
```

---

## 3. 非平稳性 = `Schedule`(升级的"形状")

强度 `i ∈ [0,1]` 是 agent 进度的函数。三个参考 schedule:

- **`LinearSchedule(per_success, cap)`** — `i = min(per_success · successes, cap)`。T9 当前行为的直接泛化(每成功一页升级一点)。
- **`StepSchedule({threshold: intensity})`** — 在成功数跨过阈值时阶跃。模拟"过了 N 次后限流档位跳变"。
- **`PlateauSchedule(ramp_until, hold)`** — 先线性爬升到某点再保持。模拟"升级到系统饱和后稳定"。

> **为什么强度由"成功数"而非"步数"驱动:** 这正是 T9 的"自适应"内核——环境**因 agent 做得好而变难**,所以无法靠"慢慢来"规避。这也是与静态基准的本质区别,且无法被 prompt 绕过。

---

## 4. 可复现性:种子化的非平稳(关键卖点)

`perturb()` **完全确定**:每步的随机决策用 `rng = Random(mix(seed, step))` 派生。这意味着:

- 同一个 `(seed)` → 逐位相同的对抗序列 → 可靠性指标的多 seed 统计才有意义。
- "非平稳"不等于"不可复现"——这是审稿人会专门检查的点,我们直接把它做成框架不变量。

---

## 5. 现实锚定(直接回击"是不是人为造作?")

这是顶会投稿**最致命**的质疑。每个对抗原语和升级形状都锚定到有据可查的真实现象:

| 框架原语 | 真实世界对应 |
|---|---|
| `transient_error(429)` 随强度增多 | 限流器在持续负载下逐步收紧(令牌桶耗尽、突发额度用完) |
| `transient_error(500)` | 上游服务在压力下的瞬时不可用 / 部署滚动 |
| `corrupt=duplicate / reorder` 随强度加重 | 缓存逐出、最终一致性副本、分页游标在写入下漂移 |
| `corrupt=drop` | 负载下的部分响应 / 截断 |
| `budget_delta < 0`(预算收紧) | 配额随时间衰减、并发配额被其他租户抢占 |
| `latency_s` 上升 | 队列堆积下的尾延迟膨胀 |
| 由"成功数"驱动升级 | 自适应限流 / 异常检测:**你越活跃,系统越收紧**(典型反爬/反滥用行为) |

论文里这张表 + 引用真实事故/SLA 文档,就是"对抗在环境里、且是真实的"的证据。

---

## 6. 与可靠性指标(Phase 2)的接口

`Perturbation.intensity` 的逐步 trace 是 Phase 2 的输入:

- **退化曲线** `reward = f(intensity)`:把同一 episode 内不同强度档的表现连成曲线,曲线下降斜率 = 单一可比标量。
- **静态 vs 非平稳对照**:同模型同任务,关/开本层,直接量化"静态满分模型在升级压力下掉多少"。
- **可靠性**:固定强度、跨 seed 跑,报告 std / 最坏情况 / Reliability@τ,而非只报均值。

---

## 7. 本轮(Phase 1)交付物

- `core.py` — `AgentProgress` / `Perturbation` / `Schedule`(+3 个具体) / `AdversaryPolicy` / `EscalatingAdversary` / `EnvironmentAdapter` / `AdversarialWrapper`。
- `adapters.py` — `ComtradeAdapter`:把 `Perturbation` 落地成 T9 那套效果(429 / 重复行 / totals 行),**证明 T9 可被新抽象复现**。
- `demo.py` — 跑一个模拟 agent,打印逐步强度 + 故障 + 重复率,对比静态 vs 非平稳。
- `tests/test_core.py` — 单调性、确定性(同 seed 同序列)、适配器落地、reset 清状态。

**本轮不做(留给后续 Phase):** 不替换 mock service 里在产的 T9 逻辑(避免动已公布基线 → Phase 3 整合);不接其他环境(Phase 3);不算最终指标(Phase 2)。

---

## 8. 设计决策(已拍板 2026-06-15 — 全部采用建议默认)

1. **升级驱动信号** = `successes`(忠于 T9)。基于近期 reward 的闭环对抗列为**消融**,不进主框架。✅
2. **观测污染原语**:表格/列表用 `duplicate/reorder/drop/noise`;非表格观测(DOM/stdout/图像)在 **Phase 3 适配每个环境时**按需扩 `corrupt` 取值(如 `truncate`/`inject_distractor`)。✅
3. **最终归属** = 论文期保持 `OpenEnv/nonstationary/` 仓内独立包,投稿时再决定是否单独发布。✅
4. **强度→概率映射** = 线性 `p = base + scale·i`(作为超参,默认线性;sigmoid 留作可选)。✅
