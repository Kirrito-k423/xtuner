# PR #1556 异步强化学习深度解析

> PR: https://github.com/InternLM/xtuner/pull/1556
> 
> 标题: `support async rl`
> 
> 状态: 已合并 (Merged)
> 
> 变更: 23个文件, +1373/-162行
> 
> 分析角度: 华为软件架构专家视角

---

## 一、PR 概述

这个 PR 是 XTuner V1 框架中异步强化学习功能的**完整实现**，相比之前分析的 commit `812c1021`，这是一个更加成熟、功能更完整的版本。

### 核心变更文件

| 文件 | 核心功能 |
|------|---------|
| `rl_colocate_trainer.py` | **新增** - 训练和推理同卡部署的训练器 |
| `producer.py` | **新增** - 异步生产策略核心实现 |
| `sampler.py` | **新增** - 采样器，支持从ABORTED/EXPIRED池采样 |
| `utils.py` (agent_loop) | **新增** - PartialRolloutHandler 处理中断样本 |
| `replay_buffer.py` | 重构 - 支持按状态查询的存储后端 |
| `rollout/utils.py` | **新增** - pause/continue 推理控制 |
| `rl_grpo_gsm8k_async.py` | 示例配置 - 展示如何配置异步RL |

---

## 二、核心概念通俗解释

### 2.1 这里的"异步"是什么意思？

**关键结论：这不是传统的"训推分离异步"，而是"数据流层面异步"。**

#### 传统异步 RL（如 IMPALA、Ape-X）

```
┌──────────────────────────────────────────────────────────────────────┐
│                    传统异步 RL 架构                                   │
├──────────────────────────────────────────────────────────────────────┤
│                                                                      │
│   ┌─────────────┐        异步         ┌─────────────┐               │
│   │   Actor     │ ──────────────────▶ │   Learner   │               │
│   │ (推理进程)   │    推送经验数据      │ (训练进程)   │               │
│   └─────────────┘                     └─────────────┘               │
│         │                                   │                       │
│         ▼                                   ▼                       │
│   独立GPU资源                          独立GPU资源                   │
│                                                                      │
│   特点：                                                              │
│   • Actor 和 Learner 在不同机器/进程上运行                            │
│   • Actor 持续采样，不受训练阻塞                                       │
│   • Learner 持续训练，不受采样阻塞                                     │
│   • 通过网络传递经验数据                                                │
│   • 存在"staleness"问题（策略滞后）                                    │
└──────────────────────────────────────────────────────────────────────┘
```

#### XTuner 的"异步"（数据流层面异步）

```
┌──────────────────────────────────────────────────────────────────────┐
│                    XTuner 异步 RL 架构                                │
├──────────────────────────────────────────────────────────────────────┤
│                                                                      │
│   时间线 ────────────────────────────────────────────────────────▶   │
│                                                                      │
│   Step 1: [Rollout ────────────────▶] [Train]                       │
│                   │                                                    │
│                   ├── 任务A 完成 → COMPLETED                           │
│                   ├── 任务B 超时 → ABORTED (存入buffer)                 │
│                   └── 任务C 超时 → ABORTED (存入buffer)                 │
│                                                                      │
│   Step 2: [Rollout ────────────────▶] [Train]                       │
│                   │                                                    │
│                   ├── 任务B 续写 → COMPLETED (partial rollout)         │
│                   ├── 任务C 续写 → ABORTED (继续等待)                   │
│                   └── 新任务D → COMPLETED                              │
│                                                                      │
│   Step 3: [Rollout ────────────────▶] [Train]                       │
│                   │                                                    │
│                   ├── 任务C 陈旧 → EXPIRED → 重新生成                   │
│                   └── 新任务E → COMPLETED                              │
│                                                                      │
│   特点：                                                              │
│   • 训练和推理在同组GPU上交替执行（非并行）                              │
│   • 样本可以跨多个 Rollout Step 完成                                   │
│   • 超发的任务被保存，后续继续生成                                      │
│   • "staleness"追踪样本的年龄                                          │
└──────────────────────────────────────────────────────────────────────┘
```

### 2.2 为什么 XTuner 团队把这叫做"异步"？

从 PR 的代码和测试用例来看，"异步"的含义是：

1. **任务级别的并发**：一次启动多个推理任务，不等所有完成就开始处理
2. **样本状态流转**：样本可以在 COMPLETED ↔ ABORTED ↔ EXPIRED 之间流转
3. **跨步续写**：一个样本可能经历多个 rollout_step 才能完成
4. **生命周期异步**：样本的产生和使用不在同一个时间点

**这与传统异步RL的本质区别**：

| 维度 | 传统异步RL | XTuner异步RL |
|------|-----------|-------------|
| 训推分离 | ✅ 是 | ❌ 否（同卡交替） |
| 并行执行 | ✅ 是 | ❌ 否（串行交替） |
| 数据陈旧度 | 策略版本滞后 | 样本年龄追踪 |
| 通信方式 | 跨进程/跨机器 | 同进程内存 |

---

## 三、架构设计详解

### 3.1 整体架构图

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                         RLColocateTrainer                                   │
│                    (训练 + 推理同卡部署协调器)                                │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│   ┌─────────────────────────────────────────────────────────────────────┐   │
│   │                      AgentLoopManager                               │   │
│   │                                                                     │   │
│   │   ┌─────────────────┐    ┌─────────────────────────────────────┐   │   │
│   │   │    Sampler      │◀──▶│         AsyncProduceStrategy        │   │   │
│   │   │                 │    │                                     │   │   │
│   │   │ • sample_from_  │    │  • over_sample_threshold            │   │   │
│   │   │   dataloader()  │    │  • enable_partial_rollout           │   │   │
│   │   │                 │    │  • tail_batch_stale_threshold       │   │   │
│   │   │ • sample_from_  │    │  • tail_batch_trigger_size          │   │   │
│   │   │   buffer()      │    │                                     │   │   │
│   │   └────────┬────────┘    └────────────────┬────────────────────┘   │   │
│   │            │                              │                         │   │
│   │            │         produce_batch()      │                         │   │
│   │            │◀─────────────────────────────┘                         │   │
│   │            │                                                        │   │
│   │            ▼                                                        │   │
│   │   ┌─────────────────────────────────────────────────────────────┐   │   │
│   │   │                   AgentLoop (抽象层)                         │   │   │
│   │   │                                                             │   │   │
│   │   │   ├── SingleTurnAgentLoop (单轮对话)                        │   │   │
│   │   │   └── GSM8KToolAgentLoop (多轮工具调用)                      │   │   │
│   │   └─────────────────────────────────────────────────────────────┘   │   │
│   │                                                                      │   │
│   └──────────────────────────────────────────────────────────────────────┘   │
│                                                                             │
│   ┌──────────────────────────────────────────────────────────────────────┐  │
│   │                         ReplayBuffer (Async)                         │  │
│   │                                                                      │  │
│   │   StorageItem: { item, uid, timestamp, task_name, status, staleness} │  │
│   │                                                                      │  │
│   │   ┌─────────────┐ ┌─────────────┐ ┌─────────────┐ ┌─────────────┐   │  │
│   │   │ COMPLETED   │ │  ABORTED    │ │  EXPIRED    │ │  FAILED     │   │  │
│   │   │   Pool      │ │   Pool      │ │   Pool      │ │   Pool      │   │  │
│   │   └─────────────┘ └─────────────┘ └─────────────┘ └─────────────┘   │  │
│   │                                                                      │  │
│   │   Query: { task_name, status, staleness }                           │  │
│   └──────────────────────────────────────────────────────────────────────┘  │
│                                                                             │
│   ┌──────────────────────────────────────────────────────────────────────┐  │
│   │                    Training Worker (FSDP)                            │  │
│   │                                                                      │  │
│   │   fit():                                                             │  │
│   │     for step in rollout_steps:                                       │  │
│   │       agent_loop_manager.produce_batch()  # Rollout                  │  │
│   │       replay_buffer.get(COMPLETED)        # 取训练数据                │  │
│   │       train_step()                        # 训练                     │  │
│   │       update_weights()                    # 同步权重到RolloutWorker   │  │
│   └──────────────────────────────────────────────────────────────────────┘  │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

### 3.2 核心组件详解

#### 3.2.1 AsyncProduceStrategy（异步生产策略）

这是整个异步逻辑的核心控制器：

```python
class AsyncProduceStrategyConfig:
    over_sample_threshold: float = 0.0      # 超发比例阈值
    enable_partial_rollout: bool = False    # 是否启用部分续写
    tail_batch_stale_threshold: int = 0     # 陈旧度阈值（超过则标记EXPIRED）
    tail_batch_trigger_size: int = 0        # 触发tail batch的EXPIRED数量
```

**四个核心参数的作用**：

| 参数 | 默认值 | 作用 |
|------|-------|------|
| `over_sample_threshold` | 0.0 | 控制超发任务数量。值为 1.0 表示额外发出 batch_size 数量的任务 |
| `enable_partial_rollout` | False | ABORTED 样本是否续写已有 token，还是从头生成 |
| `tail_batch_stale_threshold` | 0 | staleness 超过此值的样本被标记为 EXPIRED |
| `tail_batch_trigger_size` | 0 | EXPIRED 样本达到此数量后，从 EXPIRED 池重新采样 |

#### 3.2.2 Sampler（采样器）

采样器是数据来源的统一入口：

```python
class Sampler:
    async def sample(self, task_name: str, group_status: Status | None = None):
        if group_status is not None:
            # 优先从 ReplayBuffer 对应状态池中取
            buffer_data = await self.replay_buffer.get(
                1, task_name=task_name, group_status=group_status
            )
            if buffer_data:
                return buffer_data[0]  # 复用已有样本
        # 从数据集取新样本
        return self.sample_from_dataloader()
```

**采样优先级**：
1. 如果指定了 `group_status`，优先从 ReplayBuffer 对应池中取
2. 取不到时，从 dataloader 取新样本

---

## 四、AgentLoop 设计分析

### 4.1 "Agent" 的概念

在 XTuner V1 RL 框架中，**Agent = LLM + 工具调用能力 + 多轮交互**。

这个命名不是随意的选择，而是明确指向 **Agentic RL（智能体强化学习）** 的能力扩展。

### 4.2 AgentLoop 继承体系

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                          AgentLoop 继承体系                                  │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│   AgentLoop (抽象基类)                                                       │
│       │                                                                     │
│       │  核心方法：                                                          │
│       │  • generate_sample() - 生成一个样本                                 │
│       │  • generate_group()  - 并发生成一组样本                             │
│       │  • judge_sample()    - 评判样本（调用 Judger）                       │
│       │                                                                     │
│       ├── SingleTurnAgentLoop                                               │
│       │       └── 单轮对话：prompt → response → done                        │
│       │                                                                     │
│       └── GSM8KToolAgentLoop                                                │
│               └── 多轮工具调用：prompt → response → tool_call → execute     │
│                   → response → ... → done                                   │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

### 4.3 两种 AgentLoop 实现对比

#### SingleTurnAgentLoop（单轮对话）

```python
class SingleTurnAgentLoop(AgentLoop):
    async def generate_sample(self, rollout_state, **kwargs):
        # 1. 预处理（支持 partial rollout）
        rollout_state = self.partial_rollout_handler.preprocess(...)
        
        # 2. LLM 生成
        rollout_state = await self.rollout_ctl.generate.remote(rollout_state)
        
        # 3. 后处理
        rollout_state = self.partial_rollout_handler.postprocess(...)
        
        # 4. 评判（如果完成）
        if rollout_state.status == Status.COMPLETED:
            rollout_state = await self.judge_sample(rollout_state)
        
        return rollout_state
```

**特点**：
- 一次 LLM 调用即完成
- 无工具调用
- 适用于标准 RLHF/PPO/GRPO 训练

#### GSM8KToolAgentLoop（多轮工具调用）

```python
class GSM8KToolAgentLoop(AgentLoop):
    async def generate_sample(self, rollout_state, **kwargs):
        cur_turn = 0
        while True:
            # 1. LLM 生成
            rollout_state = await self.rollout_ctl.generate.remote(rollout_state)
            cur_turn += 1
            
            # 2. 提取工具调用
            text, function_calls = self.extract_tool_calls(rollout_state)
            if not function_calls:
                break  # 没有工具调用，结束
            
            # 3. 执行工具
            tool_messages = []
            for function_call in function_calls:
                if function_call.name == "calc_gsm8k_reward":
                    result = self.calc_gsm8k_reward(answer, ground_truth)
                    tool_messages.append({"role": "tool", "content": ...})
            
            # 4. 将工具结果加入上下文
            cur_turn_tokens.extend(tools_response_ids)
            remaining_max_tokens = max_len - len(final_response_ids)
        
        return rollout_state
```

**特点**：
- 多轮 LLM 调用
- 支持工具调用（tool calling）
- 适用于需要外部工具的 Agent 场景

### 4.4 工具调用流程图

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    GSM8KToolAgentLoop 多轮交互流程                           │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│   用户问题: "计算 (123 + 456) * 2 的结果"                                   │
│                                                                             │
│   ┌─────────────────────────────────────────────────────────────────────┐   │
│   │  Turn 1                                                              │   │
│   │                                                                      │   │
│   │  LLM: "让我先计算加法... <tool_call>calc_gsm8k_reward, args={answer:579}
        
        Tool: calc_gsm8k_reward(579, ground_truth)
              └── 返回: {"result": 1.0, "correct": true}
        
        Context: [prompt, LLM响应, tool_response]
                                         │
                                         ▼
   ┌─────────────────────────────────────────────────────────────────────┐   │
   │  Turn 2                                                              │   │
   │                                                                      │   │
   │  LLM: "好的，加法结果是579。现在计算乘法..."                          │   │
   │       <tool_call>calc_gsm8k_reward, args={answer:1158}
        
        Tool: calc_gsm8k_reward(1158, ground_truth)
              └── 返回: {"result": 1.0, "correct": true}
                                         │
                                         ▼
   ┌─────────────────────────────────────────────────────────────────────┐   │
   │  Turn 3 (最终)                                                       │   │
   │                                                                      │   │
   │  LLM: "最终答案是 1158。"                                             │   │
   │       (无工具调用，结束)                                               │   │
   └─────────────────────────────────────────────────────────────────────┘   │
│                                                                             │
│   最终输出: 完整的多轮对话历史 + 最终答案                                    │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

### 4.5 Agent 实现对比表

| 实现 | 轮次 | 工具调用 | 适用场景 |
|------|------|---------|---------|
| `SingleTurnAgentLoop` | 单轮 | ❌ | 标准 RLHF/PPO/GRPO |
| `GSM8KToolAgentLoop` | 多轮 | ✅ `calc_gsm8k_reward` | 数学推理 + 工具验证 |

### 4.6 Roadmap 中的 Agent 规划

从 README 可以看到：

```
**Coming Soon**

- 🔄 [MPO] - Mixed Preference Optimization
- 🔄 [DAPO] - Dynamic Sampling Policy Optimization
- 🔄 **Multi-turn Agentic RL** - Advanced agent training capabilities  ← 明确规划
```

---

## 五、Agent + 同卡模式的架构问题

### 5.1 问题：工具调用阻塞训练

当前架构下，`GSM8KToolAgentLoop` 的多轮交互存在严重的效率问题：

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    GSM8KToolAgentLoop 在同卡模式下的阻塞问题                   │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│   时间线 ────────────────────────────────────────────────────────────────▶  │
│                                                                             │
│   produce_batch():                                                          │
│   │                                                                         │
│   ├── 任务1: generate_sample()                                              │
│   │   ├── LLM生成 ──▶ 工具调用 ──▶ LLM生成 ──▶ done                        │
│   │   │              └── 阻塞等待 ──┘                                       │
│   │   │                                                                     │
│   ├── 任务2: generate_sample()                                              │
│   │   └── 等待任务1完成...（GPU 空闲）                                       │
│   │                                                                         │
│   ├── 任务3: generate_sample()                                              │
│   │   └── 等待任务1完成...（GPU 空闲）                                       │
│   │                                                                         │
│   └── ... 所有任务都必须等待最慢的那个完成                                    │
│                                                                             │
│   train_step():                                                             │
│   └── 必须等 produce_batch() 完全结束才能开始                                │
│                                                                             │
│   问题：                                                                     │
│   1. GPU 在等待工具执行时完全空闲                                            │
│   2. 训练被阻塞，无法开始                                                    │
│   3. 整体效率低下                                                           │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

### 5.2 问题根源

```python
# gsm8k_with_tool.py
async def generate_sample(self, rollout_state: RolloutState, **kwargs):
    while True:
        # LLM 生成（用 GPU）
        rollout_state = await self.rollout_ctl.generate.remote(rollout_state)
        
        # 提取工具调用
        _, function_calls = self.extract_tool_calls(rollout_state)
        if not function_calls:
            break
        
        # 执行工具（CPU 操作，但会阻塞整个 sample）
        for function_call in function_calls:
            result = self.calc_gsm8k_reward(answer, ground_truth)  # ← 阻塞点
            ...
        
        # 继续下一轮 LLM 生成
        ...
```

**关键问题**：工具调用虽然在 CPU 上执行，但它阻塞了整个 `generate_sample()` 协程，导致：
- GPU 无法执行其他任务
- 训练阶段无法开始
- 整体吞吐量下降

### 5.3 解决方案对比

#### 方案1：训推分离（推荐方案）

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                         训推分离架构                                         │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│   ┌─────────────────────────────────────┐    异步    ┌────────────────────┐ │
│   │         Actor 进程                   │           │   Learner 进程     │ │
│   │                                     │           │                    │ │
│   │  ┌──────────────────────────────┐  │           │  ┌──────────────┐  │ │
│   │  │  AgentLoop (独立 GPU)         │  │           │  │  Train (独立 │  │ │
│   │  │                              │  │  Push     │  │  GPU)        │  │ │
│   │  │  while True:                 │  │  Exp      │  │              │  │ │
│   │  │    LLM生成                    │──┼──────────▶│  │  持续训练    │  │ │
│   │  │    工具调用 (阻塞但无妨)       │  │           │  │              │  │ │
│   │  │    LLM生成                    │  │           │  │              │  │ │
│   │  │    放入ReplayBuffer           │  │           │  │              │  │ │
│   │  └──────────────────────────────┘  │           │  └──────────────┘  │ │
│   │                                     │           │                    │ │
│   │  优点：Actor 阻塞不影响 Learner      │           │                    │ │
│   │  缺点：需要双倍 GPU 资源             │           │                    │ │
│   └─────────────────────────────────────┘           └────────────────────┘ │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

#### 方案2：异步工具执行（单机优化）

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    异步工具执行架构（单机优化）                               │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│   produce_batch():                                                          │
│   │                                                                         │
│   ├── 并发启动 N 个 generate_sample() 任务                                  │
│   │   │                                                                     │
│   │   ├── 任务1: LLM ──▶ 工具调用 ──┐                                      │
│   │   │                            │                                       │
│   │   ├── 任务2: LLM ──▶ 工具调用 ──┼──▶ 异步执行池（CPU）                  │
│   │   │                            │       │                               │
│   │   ├── 任务3: LLM ──▶ 工具调用 ──┘       ▼                               │
│   │   │                              结果回调后继续 LLM                     │
│   │   │                                                                     │
│   │   └── GPU 可以在等待期间执行其他任务                                     │
│   │                                                                         │
│   优点：单机资源利用率高                                                     │
│   缺点：实现复杂，需要精细调度                                               │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

### 5.4 代码中的线索

从 `agent_loop_manager.py` 的注释可以看出，团队已经意识到这个问题：

```python
class AgentLoopManager:
    # 共卡（当前实现）
    async def produce_batch(self, batch_size: int, rollout_step: int = 0):
        ...
    
    # 非共卡（TODO：未来支持）
    # async def disaggregate_produce_batch(self, batch_size: int):
    #     self._scheduler.produce_batch(batch_size, self._data_sampler, ...)
    # 
    # async def disaggregate_get_batch(self, task_name: str, batch_size: int):
    #     return self._replay_buffer.get(batch_size, task_name, Status.COMPLETED)
```

**"disaggregate"** 明确表示"分离"，即 Actor 和 Learner 分离部署。

### 5.5 当前 GSM8KToolAgentLoop 的适用性分析

| 方面 | 现状 | 影响 |
|------|------|------|
| 工具类型 | `calc_gsm8k_reward` 纯 Python 计算 | 执行快（毫秒级） |
| 阻塞时间 | 短 | 影响有限 |
| 适用场景 | 数学推理验证 | 可接受 |

**真正需要训推分离的场景**：
- 外部 API 调用（如搜索、代码执行）
- 长时间计算（如复杂推理、模拟）
- 需要等待外部响应的场景（如人类反馈）

---

## 六、核心流程详解

### 6.1 produce_batch() 完整流程

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    AsyncProduceStrategy.produce_batch()                     │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  1. continue_generation()                                                   │
│     └── 唤醒 RolloutController，准备接收新任务                               │
│                                                                             │
│  2. _process_leftover_samples()                                             │
│     ├── 检查上一轮遗留的 COMPLETED 样本                                      │
│     ├── if tail_batch_stale_threshold > 0:                                  │
│     │       标记 stale 样本为 EXPIRED                                        │
│     └── elif not enable_partial_rollout:                                    │
│             标记为 ABORTED（下轮重新生成）                                    │
│                                                                             │
│  3. 计算并发需求                                                             │
│     ├── previously_completed = buffer.count(COMPLETED)                      │
│     ├── expired_count = buffer.count(EXPIRED)                               │
│     ├── if expired >= trigger_size:                                         │
│     │       进入 tail-batch 模式                                             │
│     │       data_concurrency = batch_size - previously_completed            │
│     └── else:                                                               │
│             data_concurrency = (1 + over_sample_threshold) * batch_size     │
│                                                                             │
│  4. 初始下发任务                                                             │
│     ├── if tail-batch mode:                                                 │
│     │       从 EXPIRED 池采样                                                │
│     └── else:                                                               │
│             从 ABORTED 池或 dataloader 采样                                  │
│     └── 启动 data_concurrency 个并发任务                                     │
│                                                                             │
│  5. 循环收集样本                                                             │
│     ┌───────────────────────────────────────────────────────────────────┐   │
│     │  while completed < batch_size:                                     │   │
│     │      done_tasks = await asyncio.wait(pending_tasks)               │   │
│     │      for task in done_tasks:                                       │   │
│     │          items = task.result()                                     │   │
│     │          if is_valid(items):                                       │   │
│     │              completed += 1                                        │   │
│     │          update_expired_status(items)  # 更新 EXPIRED 状态          │   │
│     │          buffer.put(items)                                         │   │
│     │      # 动态补充任务                                                 │   │
│     │      if pending + completed < data_concurrency:                    │   │
│     │          补充新任务                                                 │   │
│     └───────────────────────────────────────────────────────────────────┘   │
│                                                                             │
│  6. _cleanup_pending_tasks()                                                │
│     ├── pause_generation() → 发送 abort 信号到推理引擎                       │
│     ├── 等待所有 pending 任务完成                                            │
│     └── 将结果存入 buffer（状态为 ABORTED）                                   │
│                                                                             │
│  7. 返回 buffer.get(batch_size, COMPLETED)                                  │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

### 6.2 样本状态流转图

```
                    ┌─────────────────────────────────────┐
                    │           初始状态                   │
                    │         Status.INIT                 │
                    └─────────────────┬───────────────────┘
                                      │
                                      ▼
                    ┌─────────────────────────────────────┐
                    │         generate_sample()           │
                    │        调用推理引擎生成               │
                    └─────────────────┬───────────────────┘
                                      │
              ┌───────────────────────┼───────────────────────┐
              │                       │                       │
              ▼                       ▼                       ▼
    ┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
    │   COMPLETED     │    │    ABORTED      │    │    FAILED       │
    │  (正常完成)      │    │   (被中断)       │    │   (错误)        │
    └────────┬────────┘    └────────┬────────┘    └─────────────────┘
             │                      │
             │                      │
             │                      ▼
             │            ┌─────────────────────────────────────┐
             │            │     enable_partial_rollout?         │
             │            └─────────────────┬───────────────────┘
             │                              │
             │              ┌───────────────┴───────────────┐
             │              │                               │
             │              ▼                               ▼
             │    ┌─────────────────┐             ┌─────────────────┐
             │    │   续写已有内容   │             │   下轮从头生成   │
             │    │ (preprocess拼接) │             │                 │
             │    └────────┬────────┘             └─────────────────┘
             │             │
             │             │ 多轮后仍未完成
             │             ▼
             │    ┌─────────────────────────────────────┐
             │    │    staleness >= threshold?          │
             │    └─────────────────┬───────────────────┘
             │                      │
             │                      ▼
             │            ┌─────────────────┐
             │            │    EXPIRED      │
             │            │   (过期丢弃)     │
             │            └────────┬────────┘
             │                     │
             │                     │ tail-batch mode
             │                     ▼
             │            ┌─────────────────────────────────────┐
             │            │   从 EXPIRED 池重新采样              │
             │            │   重置 response_ids = []            │
             │            │   从头生成                          │
             │            └─────────────────┬───────────────────┘
             │                              │
             └──────────────────────────────┘
                                            │
                                            ▼
                                  ┌─────────────────┐
                                  │   用于训练      │
                                  │  (被消费掉)     │
                                  └─────────────────┘
```

---

## 七、如何开启异步 RL

### 7.1 配置示例

```python
from xtuner.v1.rl.agent_loop import (
    AgentLoopManagerConfig,
    SingleTurnAgentLoopConfig,
    AsyncProduceStrategyConfig,
    SamplerConfig,
)
from xtuner.v1.rl.replay_buffer import AsyncReplayBufferConfig
from xtuner.v1.train.rl_colocate_trainer import RLColocateTrainerConfig

# 1. 采样器配置
sampler_config = SamplerConfig(
    dataloader_cfg=dataloader_cfg,
    prompt_repeat_k=5,  # 每个 prompt 重复采样 5 次
)

# 2. Agent Loop 配置
agent_loop_config = SingleTurnAgentLoopConfig(
    hf_checkpoint=model_path,
    sample_params=SampleParams(
        max_tokens=8192,
        temperature=1.0,
        top_k=0,
        top_p=1.0,
    ),
)

# 3. 异步生产策略配置（核心）
produce_strategy_config = AsyncProduceStrategyConfig(
    over_sample_threshold=0.8,        # 超发 80% 的任务
    enable_partial_rollout=True,      # 启用部分续写
    tail_batch_stale_threshold=1,     # staleness >= 1 标记为过期
    tail_batch_trigger_size=64,       # 64 个过期样本触发 tail-batch
)

# 4. Agent Loop Manager 配置
agent_loop_manager_cfg = AgentLoopManagerConfig(
    task_name="train_task",
    agent_loop_config=agent_loop_config,
    produce_strategy_config=produce_strategy_config,
    sampler_config=sampler_config,
)

# 5. Trainer 配置
trainer = RLColocateTrainerConfig(
    resources=resources,
    train_worker_cfg=train_worker_cfg,
    rollout_config=rollout_config,
    judger_config=judger_config,
    tokenizer_path=model_path,
    replay_buffer_config=AsyncReplayBufferConfig(),  # 使用异步缓冲区
    agent_loop_manager_cfg=agent_loop_manager_cfg,
    # ... 其他配置
)
```

### 7.2 关键参数说明

| 参数 | 推荐值 | 说明 |
|------|-------|------|
| `over_sample_threshold` | 0.5 ~ 2.0 | 超发比例。越大并发任务越多，但ABORTED样本也越多 |
| `enable_partial_rollout` | True | 推荐 True，避免重复生成已有内容 |
| `tail_batch_stale_threshold` | 1 ~ 3 | 陈旧度阈值。越大允许样本存在越久 |
| `tail_batch_trigger_size` | batch_size | 触发 tail-batch 的阈值 |

---

## 八、是否训推异卡？

### 8.1 结论：**否，训练和推理在同组 GPU 上**

从代码可以清晰看出：

```python
# rl_colocate_trainer.py
class RLColocateTrainer:
    def __init__(self, ...):
        # 训练和推理共享同一个 placement group
        self._pg = AutoAcceleratorWorkers.build_placement_group(resources)
        
        # 训练 worker 使用这个 pg
        self.train_controller = train_worker_cfg.build(self._pg)
        
        # 推理 controller 也使用同一个 pg
        self.rollout_controller = rollout_config.build(self._pg)
```

**"Colocate"的含义就是"同卡部署"**。

### 8.2 训练和推理的执行方式

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                         训练循环 (fit)                                       │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│   for step in range(rollout_steps):                                         │
│       │                                                                     │
│       │  ┌─────────────────────────────────────────────────────────────┐   │
│       ├──▶│  Rollout 阶段 (使用 GPU 做推理)                              │   │
│       │   │  agent_loop_manager.produce_batch()                        │   │
│       │   │  - 所有 GPU 用于推理                                         │   │
│       │   └─────────────────────────────────────────────────────────────┘   │
│       │                                                                     │
│       │  ┌─────────────────────────────────────────────────────────────┐   │
│       ├──▶│  训练阶段 (使用 GPU 做训练)                                  │   │
│       │   │  replay_buffer.get(COMPLETED)                               │   │
│       │   │  train_step()                                               │   │
│       │   │  - 所有 GPU 用于训练                                         │   │
│       │   └─────────────────────────────────────────────────────────────┘   │
│       │                                                                     │
│       │  update_weights()  # 同步权重到推理引擎                            │
│       │                                                                     │
│       ▼                                                                     │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘

时间线：[Rollout] ──▶ [Train] ──▶ [Rollout] ──▶ [Train] ──▶ ...
             │         │            │          │
             └─────────┴────────────┴──────────┘
                   GPU 交替用于推理和训练
```

---

## 九、是否是传统异步 RL？

### 9.1 结论：**否，这是"数据流层面异步"，非传统异步 RL**

### 9.2 传统异步 RL vs XTuner 异步 RL 对比

| 维度 | 传统异步 RL (IMPALA, Ape-X) | XTuner 异步 RL |
|------|---------------------------|---------------|
| **架构** | Actor-Learner 分离 | 单进程同卡交替 |
| **并行性** | Actor 和 Learner 并行执行 | Rollout 和 Train 串行交替 |
| **资源** | 需要独立 GPU 资源 | 共享 GPU 资源 |
| **通信** | 跨进程/跨机器网络传输 | 内存共享 |
| **Staleness** | 策略版本滞后 | 样本年龄追踪 |
| **适用场景** | 大规模分布式训练 | 单机多卡训练 |

---

## 十、总结

### 10.1 核心价值

1. **提高 GPU 利用率**：超发任务填补推理等待时间
2. **避免重复计算**：partial rollout 复用已生成的 token
3. **数据新鲜度控制**：staleness 机制淘汰过期样本
4. **灵活配置**：参数可调，适应不同场景
5. **Agent 能力扩展**：`AgentLoop` 抽象层支持多轮工具调用

### 10.2 适用场景

- 单机多卡 RL 训练
- 推理延迟波动大的场景
- 需要数据新鲜度保证的场景
- 单轮对话的 RLHF/PPO/GRPO 训练

### 10.3 不适用场景

- 需要大规模分布式训练（应考虑传统异步 RL）
- 需要训推完全并行（应考虑分离部署）
- Agent + 长时间工具调用（当前架构效率低）

### 10.4 待优化方向

| 方向 | 现状 | 建议 |
|------|------|------|
| Agent 工具调用 | 同步阻塞执行 | 实现训推分离（`disaggregate` 模式） |
| 工具执行 | 单线程 | 异步执行池 |
| 多轮交互 | 单样本阻塞 | 批量工具执行 |

---

## 附录：相关文件路径

```
xtuner/v1/
├── train/
│   └── rl_colocate_trainer.py      # 训练器主文件
├── rl/
│   ├── agent_loop/
│   │   ├── __init__.py
│   │   ├── producer.py             # 异步生产策略
│   │   ├── sampler.py              # 采样器
│   │   ├── agent_loop.py           # AgentLoop 基类
│   │   ├── agent_loop_manager.py   # AgentLoop 管理器
│   │   ├── single_turn_agent_loop.py   # 单轮 Agent
│   │   ├── gsm8k_with_tool.py      # 多轮工具调用 Agent
│   │   └── utils.py                # PartialRolloutHandler
│   ├── rollout/
│   │   └── utils.py                # pause/continue 控制
│   ├── replay_buffer.py            # 重放缓冲区
│   └── ...
├── data_proto/
│   └── rl_data.py                  # RolloutState, Status
└── ...

examples/v1/config/
└── rl_grpo_gsm8k_async.py          # 示例配置
```