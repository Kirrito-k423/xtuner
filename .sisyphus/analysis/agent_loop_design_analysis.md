# AgentLoop 设计分析

> 分析对象: XTuner V1 RL 框架中的 `AgentLoop` 模块
> 
> 分析角度: 华为软件架构专家视角

---

## 一、"Agent" 的概念定义

在 XTuner V1 RL 框架中，**Agent = LLM + 工具调用能力 + 多轮交互**。

这个命名不是随意的选择，而是明确指向 **Agentic RL（智能体强化学习）** 的能力扩展。

### 与传统 RLHF 的区别

| 维度 | 传统 RLHF | Agentic RL |
|------|----------|------------|
| 交互轮次 | 单轮 | 多轮 |
| 工具调用 | 无 | 支持 |
| 上下文管理 | 简单 | 复杂（需要拼接多轮历史） |
| 训练目标 | 单轮回复质量 | 任务完成能力 |

---

## 二、AgentLoop 继承体系

```
AgentLoop (抽象基类)
    │
    │  核心方法：
    │  - generate_sample() : 生成一个样本
    │  - generate_group()  : 并发生成一组样本
    │  - judge_sample()    : 评判样本（调用 Judger）
    │
    │  核心属性：
    │  - rollout_ctl      : 推理控制器
    │  - tokenizer        : 分词器
    │  - sample_params    : 采样参数
    │  - judger           : 评判器
    │
    ├── SingleTurnAgentLoop
    │       └── 单轮对话：prompt -> response -> done
    │
    └── GSM8KToolAgentLoop
            └── 多轮工具调用：prompt -> response -> tool_call -> execute
                -> response -> ... -> done
```

---

## 三、两种 AgentLoop 实现详解

### 3.1 SingleTurnAgentLoop（单轮对话）

```python
class SingleTurnAgentLoop(AgentLoop):
    async def generate_sample(self, rollout_state, **kwargs):
        enable_partial_rollout = kwargs.get("enable_partial_rollout", False)
        rollout_step = kwargs.get("rollout_step", 0)

        # 1. 预处理（支持 partial rollout 续写）
        rollout_state = self.partial_rollout_handler.preprocess(
            rollout_state, enable_partial_rollout
        )
        
        # 2. LLM 生成
        rollout_state = await self.rollout_ctl.generate.remote(rollout_state)
        
        # 3. 后处理（拼接历史 + 更新 staleness）
        rollout_state = self.partial_rollout_handler.postprocess(
            rollout_state, rollout_step
        )
        
        # 4. 评判（如果完成）
        if rollout_state.status == Status.COMPLETED:
            rollout_state = await self.judge_sample(rollout_state)
        
        return rollout_state
```

**特点**：
- 一次 LLM 调用即完成
- 无工具调用
- 支持 partial rollout（中断后续写）
- 适用于标准 RLHF/PPO/GRPO 训练

### 3.2 GSM8KToolAgentLoop（多轮工具调用）

```python
class GSM8KToolAgentLoop(AgentLoop):
    async def generate_sample(self, rollout_state, **kwargs):
        cur_turn = 0
        while True:
            # 1. LLM 生成
            rollout_state = await self.rollout_ctl.generate.remote(rollout_state)
            cur_turn += 1
            
            # 2. 提取工具调用（解析特殊格式）
            text, function_calls = self.extract_tool_calls(rollout_state)
            if not function_calls:
                break  # 没有工具调用，结束
            
            # 3. 执行工具
            for function_call in function_calls:
                if function_call.name == "calc_gsm8k_reward":
                    result = self.calc_gsm8k_reward(answer, ground_truth)
                    # 构造工具返回消息
            
            # 4. 将工具结果加入上下文，继续下一轮
            cur_turn_tokens.extend(tools_response_ids)
            remaining_max_tokens = max_len - len(final_response_ids)
            
            # 5. 检查是否达到最大轮次或 token 限制
            if cur_turn >= self.max_turns or remaining_max_tokens <= 0:
                break
        
        return rollout_state
```

**特点**：
- 多轮 LLM 调用
- 支持工具调用（tool calling）
- 复杂的上下文管理
- 适用于需要外部工具的 Agent 场景

---

## 四、工具调用流程图

```
用户问题: "计算 (123 + 456) * 2 的结果"

Turn 1:
  LLM: "让我先计算加法..." [工具调用: calc_gsm8k_reward, args={answer:579}]
  
  Tool: calc_gsm8k_reward(579, ground_truth)
        返回: {"result": 1.0, "correct": true}
  
  Context: [prompt, LLM响应, tool_response]
                    |
                    v
Turn 2:
  LLM: "好的，加法结果是579。现在计算乘法..." [工具调用: calc_gsm8k_reward, args={answer:1158}]
  
  Tool: calc_gsm8k_reward(1158, ground_truth)
        返回: {"result": 1.0, "correct": true}
                    |
                    v
Turn 3 (最终):
  LLM: "最终答案是 1158。" (无工具调用，结束)

最终输出: 完整的多轮对话历史 + 最终答案
```

---

## 五、Agent 实现对比表

| 实现 | 轮次 | 工具调用 | 上下文管理 | 适用场景 |
|------|------|---------|-----------|---------|
| `SingleTurnAgentLoop` | 单轮 | 无 | 简单 | RLHF/PPO/GRPO |
| `GSM8KToolAgentLoop` | 多轮 | calc_gsm8k_reward | 复杂（拼接多轮） | 数学推理 + 工具验证 |

---

## 六、Roadmap 中的 Agent 规划

从 XTuner README 可以看到：

```
Coming Soon

- MPO - Mixed Preference Optimization
- DAPO - Dynamic Sampling Policy Optimization
- Multi-turn Agentic RL - Advanced agent training capabilities  <-- 明确规划
```

---

## 七、架构问题：Agent + 同卡模式的效率瓶颈

### 7.1 问题根源

当前架构下，`GSM8KToolAgentLoop` 的多轮交互存在**严重的效率问题**：

```
produce_batch() 执行流程:

任务1: generate_sample()
  ├── LLM生成 (GPU)
  ├── 工具调用 (CPU, 但阻塞整个协程)  <-- 阻塞点
  ├── LLM生成 (GPU)
  └── done

任务2: generate_sample()
  └── 等待任务1完成... (GPU 空闲)

任务3: generate_sample()
  └── 等待任务1完成... (GPU 空闲)

train_step():
  └── 必须等 produce_batch() 完全结束才能开始
```

**问题**：
1. GPU 在等待工具执行时完全空闲
2. 训练被阻塞，无法开始
3. 整体效率低下

### 7.2 问题代码位置

```python
# gsm8k_with_tool.py
async def generate_sample(self, rollout_state, **kwargs):
    while True:
        # LLM 生成（用 GPU）
        rollout_state = await self.rollout_ctl.generate.remote(rollout_state)
        
        # 提取工具调用
        _, function_calls = self.extract_tool_calls(rollout_state)
        if not function_calls:
            break
        
        # 执行工具（CPU 操作，但会阻塞整个 sample）
        for function_call in function_calls:
            result = self.calc_gsm8k_reward(answer, ground_truth)  # <-- 阻塞点
            ...
```

### 7.3 当前 GSM8KToolAgentLoop 的适用性

| 方面 | 现状 | 影响 |
|------|------|------|
| 工具类型 | calc_gsm8k_reward 纯 Python 计算 | 执行快（毫秒级） |
| 阻塞时间 | 短 | 影响有限 |
| 适用场景 | 数学推理验证 | **可接受** |

**真正需要训推分离的场景**：
- 外部 API 调用（如搜索、代码执行）
- 长时间计算（如复杂推理、模拟）
- 需要等待外部响应的场景（如人类反馈）

---

## 八、解决方案对比

### 方案1：训推分离（推荐）

```
Actor 进程 (独立 GPU)              Learner 进程 (独立 GPU)
                              
  AgentLoop                        Train
    |                                |
    | LLM生成                        | 持续训练
    v                                |
  工具调用 (阻塞但无妨)               |
    |                                |
    | LLM生成                        |
    v                                |
  放入ReplayBuffer ─────────────────▶ 获取数据训练
                                  
优点：Actor 阻塞不影响 Learner
缺点：需要双倍 GPU 资源
```

### 方案2：异步工具执行（单机优化）

```
produce_batch():

  并发启动 N 个 generate_sample() 任务
  
    任务1: LLM -> 工具调用 ──┐
                           |
    任务2: LLM -> 工具调用 ──┼──▶ 异步执行池 (CPU)
                           |       |
    任务3: LLM -> 工具调用 ──┘       v
                              结果回调后继续 LLM

优点：单机资源利用率高
缺点：实现复杂，需要精细调度
```

### 方案3：批量工具执行

```
produce_batch():

  Phase 1: LLM 生成 (批量)
    └── 所有任务并发执行 LLM forward
  
  Phase 2: 收集工具调用
    └── 提取所有需要执行的工具调用
  
  Phase 3: 批量执行工具
    └── 批量调用工具（可并行化）
  
  Phase 4: LLM 继续生成 (批量)
    └── 带上工具结果继续生成

优点：GPU 利用率高，工具执行可并行
缺点：需要重构 generate_sample 逻辑
```

---

## 九、代码中的扩展预留

从 `agent_loop_manager.py` 的注释可以看出，团队已经意识到训推分离的需求：

```python
class AgentLoopManager:
    # 共卡（当前实现）
    async def produce_batch(self, batch_size: int, rollout_step: int = 0):
        ...
    
    # 非共卡（TODO：未来支持）
    # async def disaggregate_produce_batch(self, batch_size: int):
    #     ...
    # 
    # async def disaggregate_get_batch(self, task_name: str, batch_size: int):
    #     return self._replay_buffer.get(batch_size, task_name, Status.COMPLETED)
```

**"disaggregate"** 明确表示"分离"，即 Actor 和 Learner 分离部署。

---

## 十、总结

### 10.1 核心观点

| 问题 | 答案 |
|------|------|
| "Agent" 是什么？ | LLM + 工具调用 + 多轮交互 |
| 是否要接入 Agent？ | **已经部分实现**（GSM8KToolAgentLoop） |
| 后续规划？ | **Multi-turn Agentic RL** 在 Roadmap 中 |
| 当前架构问题？ | 同卡模式下工具调用阻塞训练 |

### 10.2 设计评价

**优点**：
- `AgentLoop` 抽象层设计合理，易于扩展
- 支持单轮和多轮两种模式
- 代码结构清晰，职责分明

**不足**：
- 同卡模式下 Agent 效率低
- 缺少异步工具执行机制
- `disaggregate` 模式尚未实现

### 10.3 建议

1. **短期**：当前 GSM8KToolAgentLoop 可用于工具执行快的场景
2. **中期**：实现异步工具执行池，提高单机效率
3. **长期**：实现 `disaggregate` 模式，支持训推分离

---

## 附录：相关文件路径

```
xtuner/v1/rl/agent_loop/
├── __init__.py
├── agent_loop.py              # AgentLoop 基类
├── agent_loop_manager.py      # AgentLoop 管理器
├── single_turn_agent_loop.py  # 单轮 Agent
├── gsm8k_with_tool.py         # 多轮工具调用 Agent
├── sampler.py                 # 采样器
├── producer.py                # 生产策略
└── utils.py                   # PartialRolloutHandler
```