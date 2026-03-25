# 异步强化学习 (Async RL) 功能解析

> 提交: `812c1021efb37c911faee11b4b7ef27b7a0a1373`
> 
> 作者: InternLM Team
> 
> 分析角度: 华为软件架构专家视角

---

## 一、提交概述

这个提交为 XTuner 框架引入了 **异步强化学习 (Async Reinforcement Learning)** 能力，核心目标是解决传统同步 RL 训练中的效率瓶颈问题。

### 核心文件变更

| 文件 | 变更行数 | 核心功能 |
|------|---------|---------|
| `replay_buffer.py` | +452/-231 | 重构采样器和存储，支持过期数据 |
| `flow.py` | +220/-71 | 数据流异步执行，过时阈值控制 |
| `rollout/worker.py` | +121/-20 | 部分rollout，中断信号处理 |
| `rl_data.py` | +91/-5 | 版本追踪，增量更新数据结构 |
| `rl_trainer.py` | +32/-11 | TensorBoard指标，版本分布统计 |

---

## 二、通俗解释：什么是异步RL？

### 传统同步RL的问题

想象你在餐厅吃饭：

```
┌─────────────────────────────────────────────────────────────┐
│                    同步模式（传统）                           │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│   厨师做菜 ──▶ 上菜 ──▶ 客人吃完 ──▶ 收盘子 ──▶ 厨师做菜    │
│      │                           │                         │
│      └───── 必须等客人吃完 ───────┘                         │
│                                                             │
│   问题：厨师在等客人时闲着，效率低                            │
└─────────────────────────────────────────────────────────────┘
```

### 异步RL的解决方案

```
┌─────────────────────────────────────────────────────────────┐
│                    异步模式（本提交）                         │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│   厨师做菜1 ──▶ 做菜2 ──▶ 做菜3 ──▶ ...                     │
│       │                                                     │
│       ▼                                                     │
│   客人A吃饭 ◀── 上菜1                                       │
│   客人B吃饭 ◀── 上菜2                                       │
│   客人C吃饭 ◀── 上菜3                                       │
│                                                             │
│   优势：厨师持续工作，不用等                                 │
└─────────────────────────────────────────────────────────────┘
```

**核心思想**：数据生成（rollout）和模型训练可以并行进行，不必等待一个完整的batch全部生成完才开始训练。

---

## 三、核心概念详解

### 1. Partial Rollout（部分Rollout）

**问题**：生成超长回答时，可能超出模型上下文长度限制。

**解决方案**：分段生成，每次只生成一部分，累积到最终回答。

```
┌────────────────────────────────────────────────────────────┐
│                  Partial Rollout 示例                       │
├────────────────────────────────────────────────────────────┤
│                                                            │
│  第一次生成: "我来回答这个问题。首先..."                     │
│       │                     │                              │
│       │              version=0                             │
│       ▼                                                    │
│  第二次生成: "...我们需要考虑以下几点..."                    │
│       │                     │                              │
│       │              version=1                             │
│       ▼                                                    │
│  第三次生成: "...综上所述，答案是X。"                        │
│                             │                              │
│                      version=2 (完成)                      │
│                                                            │
│  最终结果 = 拼接所有版本的内容                               │
└────────────────────────────────────────────────────────────┘
```

**代码实现**（`rl_data.py`）：

```python
class RLRolloutResponseItem:
    # 新增字段：追踪版本化内容
    versioned_response: list[str] = []           # 每个版本的文本
    versioned_response_ids: list[list[int]] = [] # 每个版本的token
    versioned_num_return_tokens: list[int] = []  # 每个版本的长度
    
    def update(self, other: Self):
        """增量更新：将新版本的内容追加到现有内容"""
        self.response += other.response           # 追加文本
        self.response_ids.extend(other.response_ids)  # 追加token
        self.versioned_response.append(other.response)  # 记录版本
```

### 2. Staleness Threshold（过时阈值）

**问题**：异步训练时，部分样本可能来自"旧版本"的模型，是否还能用于训练？

**解决方案**：设置一个阈值，允许一定比例的"过时"样本参与训练。

```
┌────────────────────────────────────────────────────────────┐
│                  Staleness Threshold 示例                   │
├────────────────────────────────────────────────────────────┤
│                                                            │
│  设定 staleness_threshold = 0.2                            │
│  目标 batch_size = 100                                     │
│                                                            │
│  则允许的过时样本数量 = 100 × 0.2 = 20                      │
│                                                            │
│  ┌─────────────────────────────────────────────────┐       │
│  │  Batch 组成:                                     │       │
│  │  ├─ 最新样本 (version=当前): 80个 ✓              │       │
│  │  └─ 过时样本 (version<当前): 20个 ✓ (在阈值内)   │       │
│  └─────────────────────────────────────────────────┘       │
│                                                            │
│  好处：提高数据利用率，减少等待时间                          │
└────────────────────────────────────────────────────────────┘
```

**代码实现**（`flow.py`）：

```python
# 计算并发任务数，考虑过时阈值
data_concurrency = math.ceil(
    (1 + self.staleness_threshold) * (self.target_batch_size - self.finished_samples_count)
)
# 例如：threshold=0.2, batch=100, finished=50
# data_concurrency = ceil(1.2 × 50) = 60 个并发任务
```

### 3. ReplayBuffer Storage 重构

**之前**：简单的"暂停/返回"列表

```python
# 旧结构
self._paused: List[int] = []    # 暂停的action_id
self._returned: List[int] = []  # 完成的action_id
```

**现在**：细粒度的状态管理

```python
# 新结构
self._completed_actions: Dict[int, List[int]] = defaultdict(list)  # 按版本存储完成样本
self._aborted_actions: Dict[int, List[int]] = defaultdict(list)    # 中止的样本
self._expired_actions: List[int] = []                               # 过期样本
```

**新增采样策略**：

```
┌────────────────────────────────────────────────────────────┐
│                    采样优先级                                │
├────────────────────────────────────────────────────────────┤
│                                                            │
│   1. 从 _aborted_actions 中采样（重试中断的样本）            │
│      └─ 适合：需要重新生成的情况                            │
│                                                            │
│   2. 从 _expired_actions 中采样（复用过期样本）              │
│      └─ 适合：充分利用已有数据                              │
│                                                            │
│   3. 从 DatasetSampler 采样新数据                           │
│      └─ 适合：需要全新数据                                  │
│                                                            │
└────────────────────────────────────────────────────────────┘
```

---

## 四、流程图

### 整体架构流程

```
┌─────────────────────────────────────────────────────────────────────────┐
│                         Async RL 训练流程                                │
└─────────────────────────────────────────────────────────────────────────┘

                              ┌──────────────┐
                              │   Dataset    │
                              │  (原始数据)   │
                              └──────┬───────┘
                                     │
                                     ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                          DatasetSampler                                  │
│                    (从数据集采样新的prompt)                               │
└─────────────────────────────────────────────────────────────────────────┘
                                     │
                                     ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                          ReplayBuffer                                    │
│  ┌───────────────────────────────────────────────────────────────────┐  │
│  │                        Storage                                     │  │
│  │  ┌─────────────────┐ ┌─────────────────┐ ┌─────────────────┐     │  │
│  │  │ _completed_     │ │ _aborted_       │ │ _expired_       │     │  │
│  │  │ actions         │ │ actions         │ │ actions         │     │  │
│  │  │ (完成的样本)     │ │ (中断的样本)     │ │ (过期的样本)     │     │  │
│  │  └─────────────────┘ └─────────────────┘ └─────────────────┘     │  │
│  └───────────────────────────────────────────────────────────────────┘  │
│                                     │                                    │
│                          sample() ◀─┘                                    │
│                     (按优先级采样数据)                                     │
└─────────────────────────────────────────────────────────────────────────┘
                                     │
                                     ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                            DataFlow                                      │
│                                                                          │
│    ┌─────────────────────────────────────────────────────────────┐     │
│    │               concurrent_task_runner()                        │     │
│    │                                                               │     │
│    │   ┌─────────┐  ┌─────────┐  ┌─────────┐  ┌─────────┐        │     │
│    │   │Worker 1 │  │Worker 2 │  │Worker 3 │  │Worker N │        │     │
│    │   │ (异步)  │  │ (异步)  │  │ (异步)  │  │ (异步)  │        │     │
│    │   └────┬────┘  └────┬────┘  └────┬────┘  └────┬────┘        │     │
│    │        │            │            │            │              │     │
│    │        └────────────┴────────────┴────────────┘              │     │
│    │                          │                                    │     │
│    │                          ▼                                    │     │
│    │              await asyncio.wait()                             │     │
│    │              (并发等待所有任务)                                 │     │
│    └─────────────────────────────────────────────────────────────┘     │
│                                     │                                    │
│                          run() ─────┘                                    │
│                    (返回 DataFlowResult)                                  │
└─────────────────────────────────────────────────────────────────────────┘
                                     │
                                     ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                      RolloutWorker (推理服务)                             │
│                                                                          │
│   ┌───────────────────────────────────────────────────────────────┐    │
│   │                    rollout_task()                              │    │
│   │                                                                │    │
│   │   检查是否需要继续生成:                                         │    │
│   │   ├─ max_tokens == 0 ? ─▶ 跳过，返回完成                       │    │
│   │   ├─ 最后token是EOS ? ─▶ 跳过，返回完成                         │    │
│   │   └─ 否则 ─▶ 发送推理请求                                       │    │
│   │                                                                │    │
│   │   处理部分Rollout:                                             │    │
│   │   ├─ 接收 partial_rollout_input_ids                           │    │
│   │   ├─ 计算 max_tokens = original - already_generated            │    │
│   │   └─ 发送请求，继续生成                                         │    │
│   └───────────────────────────────────────────────────────────────┘    │
│                                                                          │
│   中断处理:                                                               │
│   ┌───────────────────────────────────────────────────────────────┐    │
│   │   receive_abort_request (Event)                                │    │
│   │   ├─ 设置 ─▶ 取消正在进行的请求                                 │    │
│   │   └─ 清除 ─▶ 恢复正常工作                                       │    │
│   └───────────────────────────────────────────────────────────────┘    │
└─────────────────────────────────────────────────────────────────────────┘
                                     │
                                     ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                          RLTrainer                                       │
│                                                                          │
│   _rollout_step() ─▶ 生成数据                                            │
│        │                                                                 │
│        ▼                                                                 │
│   _train_step() ─▶ 模型训练                                              │
│        │                                                                 │
│        ▼                                                                 │
│   TensorBoard 记录:                                                       │
│   ├─ async/completed_samples_count                                       │
│   ├─ async/aborted_samples_count                                         │
│   ├─ async/expired_samples_count                                         │
│   └─ response/version_X 分布                                              │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 五、时序图

### Partial Rollout 完整时序

```
┌─────────┐    ┌───────────┐    ┌───────────────┐    ┌────────────┐    ┌──────────┐
│ Dataset │    │ReplayBuffer│   │   DataFlow    │    │RolloutWorker│   │ RLTrainer│
└────┬────┘    └─────┬─────┘    └───────┬───────┘    └──────┬─────┘    └────┬─────┘
     │               │                  │                   │               │
     │               │  sample(prompt_repeat_k)             │               │
     │               │─────────────────▶│                   │               │
     │               │                  │                   │               │
     │  next()       │                  │                   │               │
     │◀──────────────│◀─────────────────│                   │               │
     │               │                  │                   │               │
     │   data        │                  │                   │               │
     │──────────────▶│─────────────────▶│                   │               │
     │               │                  │                   │               │
     │               │                  │  rollout(prompt)  │               │
     │               │                  │──────────────────▶│               │
     │               │                  │                   │               │
     │               │                  │                   │ generate()    │
     │               │                  │                   │───────────────▶
     │               │                  │                   │               │
     │               │                  │   response (v0)   │               │
     │               │                  │◀──────────────────│               │
     │               │                  │                   │               │
     │               │                  │  [检查: 未完成]    │               │
     │               │                  │  [决定: 继续生成]  │               │
     │               │                  │                   │               │
     │               │                  │  rollout(v0 data) │               │
     │               │                  │──────────────────▶│               │
     │               │                  │                   │               │
     │               │                  │   response (v1)   │               │
     │               │                  │◀──────────────────│               │
     │               │                  │                   │               │
     │               │                  │  [检查: 未完成]    │               │
     │               │                  │  [决定: 继续生成]  │               │
     │               │                  │                   │               │
     │               │                  │  rollout(v1 data) │               │
     │               │                  │──────────────────▶│               │
     │               │                  │                   │               │
     │               │                  │   response (v2)   │               │
     │               │                  │◀──────────────────│               │
     │               │                  │                   │               │
     │               │                  │  [检查: 已完成]    │               │
     │               │                  │  finish_reason=stop│              │
     │               │                  │                   │               │
     │               │ add(completed)   │                   │               │
     │               │◀─────────────────│                   │               │
     │               │                  │                   │               │
     │               │                  │ run() 返回结果     │               │
     │               │                  │───────────────────────────────────▶│
     │               │                  │                   │               │
     │               │                  │                   │   train()     │
     │               │                  │                   │               │
```

### 中断信号传播时序

```
┌───────────┐    ┌────────────┐    ┌───────────────┐    ┌─────────────┐
│ DataFlow  │    │  Storage   │    │ RolloutWorker │    │ Inference   │
│           │    │            │    │   (Rank 0)    │    │  Server     │
└─────┬─────┘    └──────┬─────┘    └───────┬───────┘    └──────┬──────┘
      │                 │                  │                   │
      │  target_batch_size 达成             │                   │
      │                 │                  │                   │
      │  ─ ─ ─ 设置中断信号 ─ ─ ─ ─ ─ ─ ─ ─▶│                   │
      │                 │                  │                   │
      │                 │                  │ receive_abort_    │
      │                 │                  │ request.set()     │
      │                 │                  │                   │
      │                 │                  │ 取消待发送请求     │
      │                 │                  │                   │
      │                 │                  │ 返回 ABORTED       │
      │                 │◀─────────────────│                   │
      │                 │                  │                   │
      │                 │ 存入 _aborted_   │                   │
      │                 │ actions          │                   │
      │                 │                  │                   │
      │  下一个epoch    │                  │                   │
      │                 │                  │                   │
      │                 │ sample(aborted)  │                   │
      │◀────────────────│                  │                   │
      │                 │                  │                   │
      │                 │                  │ receive_abort_    │
      │                 │                  │ request.clear()   │
      │                 │                  │                   │
      │                 │                  │ 恢复正常工作       │
      │                 │                  │                   │
```

---

## 六、关键代码路径分析

### 1. 数据采样流程

```python
# replay_buffer.py
class StorageSampler:
    def sample(self, env: str, prompt_repeat_k: int) -> List[RLDataFlowItem]:
        """采样策略：优先复用，然后新生成"""
        
        # 1. 首先尝试从 aborted 样本中采样（重试中断的）
        if self._aborted_actions:
            action_id = self._pop_highest_version_action(self._aborted_actions)
            return self._get_group_samples(action_id)
        
        # 2. 然后尝试从 expired 样本中采样（复用过期的）
        if self._expired_actions:
            action_id = self._expired_actions.pop(0)
            return self._get_group_samples(action_id)
        
        # 3. 最后从数据集采样全新的
        return self.dataset_sampler.sample(env, prompt_repeat_k)
```

### 2. 并发任务调度

```python
# flow.py
async def concurrent_task_runner(self):
    """异步并发执行数据生成任务"""
    
    # 根据过时阈值计算并发数
    data_concurrency = math.ceil(
        (1 + self.staleness_threshold) * (target_batch_size - finished_count)
    )
    
    # 启动初始任务
    for _ in range(data_concurrency):
        task = create_task(self.worker_task())
        waiting_tasks.add(task)
    
    # 主循环：持续调度直到达到目标
    while finished_count < target_batch_size:
        # 非阻塞等待，最多等0.1秒
        done_tasks, pending_tasks = await asyncio.wait(
            waiting_tasks, timeout=0.1, return_when=asyncio.FIRST_COMPLETED
        )
        
        # 补充新任务
        while len(pending_tasks) + finished_count < data_concurrency:
            task = create_task(self.worker_task())
            pending_tasks.add(task)
```

### 3. Partial Rollout 实现

```python
# single_turn_env.py
async def generate(self, group_data_items, sample_params, extra_params):
    for sample in group_data_items:
        # 检查是否是部分rollout
        if "partial_rollout_input_ids" in sample.env.rollout.extra_info:
            # 已生成的长度
            current_partial_length = len(
                sample.env.rollout.extra_info["partial_rollout_input_ids"]
            )
            # 调整 max_tokens
            update_sample_params = copy.deepcopy(sample_params)
            update_sample_params.max_tokens = (
                sample_params.max_tokens - (current_partial_length - input_ids_length)
            )
            # 传递已生成的token给推理服务
            rollout_extra_info["partial_rollout_input_ids"] = \
                sample.env.rollout.extra_info["partial_rollout_input_ids"]
        
        # 发送推理请求
        fut = self.rollout_controller.rollout.remote(...)
```

---

## 七、配置示例

```python
# rl_qwen25_7B_dapo_async.py (新增配置文件)
dataflow_config = DataFlowConfig(
    global_batch_size=64,
    
    # === 异步RL 相关配置 ===
    
    # 过时阈值：允许20%的样本来自旧版本模型
    staleness_threshold=0.2,
    
    # 启用部分rollout
    enable_partial_rollout=True,
    
    # 第N步后，样本可以成为"尾部batch"候选
    tail_batch_candidate_steps=4,
    
    # 当候选数量达到此值时触发尾部batch
    tail_batch_trigger_size=64,
)
```

---

## 八、新增数据结构

### DataFlowResult

```python
class DataFlowResult(TypedDict):
    data_groups: List[List[RLDataFlowItem]]  # 生成的数据组
    mm_train_infos: List[MultimodalTrainInfo]  # 多模态训练信息
    metrics: Dict[str, Any]  # 指标数据
```

### ReplayMeta 更新

```python
@dataclass
class ReplayMeta:
    env: str = ""
    root_id: int = 0
    action_id: int = 0
    action_ref: ObjectRef = None
    observation_ids: List[int] = field(default_factory=list)
    observation_refs: List[ObjectRef] = field(default_factory=list)
    observation_versions: List[int] = field(default_factory=list)
    state: RolloutState = RolloutState.INIT
    version: int = 0  # 新增：用于 partial rollout 版本追踪
    extra_info: Dict[str, Any] = field(default_factory=dict)
```

### RLRolloutResponseItem 更新

```python
class RLRolloutResponseItem(BaseModel):
    response: str | None = None
    response_ids: list[int] | None = None
    logprobs: list[float] | None = None
    num_return_tokens: int | None = None
    
    # 新增：版本化追踪
    versioned_response: list[str] = Field(default_factory=list)
    versioned_response_ids: list[list[int]] = Field(default_factory=list)
    versioned_logprobs: list[list[float]] = Field(default_factory=list)
    versioned_num_return_tokens: list[int] = Field(default_factory=list)
    
    finish_reason: str | None = None
    extra_info: RolloutExtraInfo = Field(default_factory=dict)
    state: RolloutState = RolloutState.INIT
```

---

## 九、TensorBoard 指标

训练过程中记录的新增指标：

| 指标名称 | 说明 |
|---------|------|
| `async/completed_samples_count` | 完成的样本数量 |
| `async/aborted_samples_count` | 中止的样本数量 |
| `async/expired_samples_count` | 过期的样本数量 |
| `response/version_0` | 版本0的样本数量 |
| `response/version_1` | 版本1的样本数量 |
| `response/version_N` | 版本N的样本数量 |
| `time/generation` | 数据生成耗时 |

---

## 十、总结

这个提交实现的异步RL功能，通过以下核心机制提升了训练效率：

| 特性 | 解决的问题 | 实现方式 |
|------|-----------|---------|
| **Partial Rollout** | 超长生成超出上下文限制 | 分段生成，版本追踪，增量拼接 |
| **Staleness Threshold** | 异步训练中数据有效性控制 | 允许一定比例的过时样本参与训练 |
| **多级存储** | 数据复用与状态管理 | completed/aborted/expired 三级队列 |
| **中断信号** | 资源回收与任务取消 | Event机制，快速传播中断信号 |
| **并发调度** | 最大化GPU利用率 | asyncio并发，动态任务补充 |

### 架构设计亮点

1. **解耦设计**：Sampler 和 Storage 分离，职责清晰
2. **状态机模式**：样本状态流转清晰（INIT → COMPLETED/ABORTED → ARCHIVED）
3. **异步优先**：充分利用 asyncio 实现高并发
4. **可观测性**：丰富的 TensorBoard 指标支持训练监控
5. **容错机制**：多级重试和错误处理

### 适用场景

- 大规模 RLHF 训练
- 需要生成超长回复的场景
- 多机多卡分布式训练
- 对训练效率有高要求的场景

---

## 十一、深度解析：XTuner "异步" RL 的真正含义

> ⚠️ **重要发现**：XTuner 的 "异步 RL" 并非传统意义上的训推并行异步，而是一种 **数据层面的异步策略**。

### 11.1 训推是否异卡并行？

**答案：异卡，但串行交替执行，非并行。**

```
┌─────────────────────────────────────────────────────────────────────────┐
│                    GPU 资源分配（同一 PlacementGroup）                    │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│  配置: num_workers=8, rollout_tp_size=2                                │
│                                                                         │
│  ┌─────────────────────────────┐  ┌─────────────────────────────┐      │
│  │      Training Workers       │  │      Rollout Workers        │      │
│  │  (FSDP 分布式训练)          │  │  (LMDeploy 推理引擎)         │      │
│  │                             │  │                             │      │
│  │  GPU 0-7 (训练时占用)       │  │  GPU 0-7 (推理时占用)       │      │
│  └─────────────────────────────┘  └─────────────────────────────┘      │
│                                                                         │
│  关键：同一批 GPU，不同时使用！                                           │
│        训练时：卸载推理引擎，加载训练模型                                   │
│        推理时：卸载训练模型，加载推理引擎                                   │
└─────────────────────────────────────────────────────────────────────────┘
```

### 11.2 权重同步流程

```python
# rl_trainer.py: _sync_weights_and_save()
def _sync_weights_and_save(self, rollout_idx: int, step_timer_dict: dict):
    # 1. 卸载优化器（释放显存）
    ray.get(self._train_controller.offload.remote(target="optimizer"))
    
    # 2. 加载权重到推理引擎
    ray.get(self._rollout_env_controller.onload_weights.remote())
    
    # 3. 实际同步权重（核心！HTTP POST）
    ray.get(self._train_controller.update_weights.remote())
    
    # 4. 卸载训练模型
    ray.get(self._train_controller.offload.remote(target="model"))
    
    # 5. 加载 KV cache
    ray.get(self._rollout_env_controller.onload_kvcache.remote())
```

### 11.3 训练循环是串行的

```python
# rl_trainer.py: fit()
for rollout_idx in range(self._cur_step + 1, self._rollout_steps + 1):
    # 1. Rollout（推理阶段）- 必须等待完成
    rollout_info = self._rollout_step(rollout_idx, step_timer_dict)
    
    # 2. Train（训练阶段）- 必须等待完成
    train_log_info = self._train_step(...)
    
    # 3. Sync weights（同步阶段）- 必须等待完成
    self._sync_weights_and_save(rollout_idx, step_timer_dict)
```

**这不是真正的异步并行！这是串行交替执行。**

---

## 十二、与传统异步RL模式的对比

### 12.1 传统异步RL模式分类

| 模式 | 同步程度 | Staleness Bound | 特点 | 典型系统 |
|------|---------|-----------------|------|---------|
| **Bulk Synchronous Parallel (BSP)** | 完全同步 | s=0 | 每步必须等待所有worker完成 | 传统PPO、GRPO |
| **Stale Synchronous Parallel (SSP)** | 有界异步 | s≥1 (可配置) | 允许bounded staleness | AReaL, RollFlash |
| **One-Step-Offset Async** | 半异步 | s=1 (固定) | Rollout和训练并行，数据延迟一步 | verl One-Step-Off |
| **Full Async (ASP)** | 完全异步 | s=∞ (无界) | 完全无等待，lock-free更新 | A3C, IMPALA |

### 12.2 各模式架构对比

```
┌─────────────────────────────────────────────────────────────────────────┐
│                    Full Async（完全异步）                                │
├─────────────────────────────────────────────────────────────────────────┤
│   Actor 1 ── rollout ──▶  Buffer ◀── sample ── Learner                │
│   Actor 2 ── rollout ──▶    │              │                          │
│   Actor 3 ── rollout ──▶    │              │                          │
│   特点：Actor 持续生成，Learner 持续训练，完全并行                         │
│   权重：Actor 定期从 Learner 拉取最新权重                                 │
└─────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────┐
│                    One-Step-Offset Async                                │
├─────────────────────────────────────────────────────────────────────────┤
│   Step 1: Rollout(θ₀) ─────────────────────────────▶                   │
│                    │                                                    │
│                    ▼                                                    │
│   Step 2:         Train(θ₀, data₁) ──▶ θ₁                             │
│           Rollout(θ₁) ─────────────────────────────▶                   │
│                    │                                                    │
│                    ▼                                                    │
│   Step 3:         Train(θ₁, data₂) ──▶ θ₂                             │
│           Rollout(θ₂) ─────────────────────────────▶                   │
│   特点：Rollout 和 Train 有 1 步偏移，部分并行                            │
└─────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────┐
│                    XTuner 实际模式                                       │
├─────────────────────────────────────────────────────────────────────────┤
│   Step N:                                                               │
│   ┌──────────────────────────────────────────────────────────────┐    │
│   │  Rollout（推理）- 使用 θₙ₋₁ 权重生成数据                       │    │
│   └──────────────────────────────────────────────────────────────┘    │
│                              │ 等待完成                                 │
│                              ▼                                          │
│   ┌──────────────────────────────────────────────────────────────┐    │
│   │  Train（训练）- 使用当前 batch 数据训练，得到 θₙ               │    │
│   └──────────────────────────────────────────────────────────────┘    │
│                              │ 等待完成                                 │
│                              ▼                                          │
│   ┌──────────────────────────────────────────────────────────────┐    │
│   │  Sync Weights（权重同步）- θₙ 同步到推理引擎                    │    │
│   └──────────────────────────────────────────────────────────────┘    │
│                                                                         │
│   然后进入 Step N+1...  （串行交替）                                      │
└─────────────────────────────────────────────────────────────────────────┘
```

### 12.3 XTuner vs 传统异步RL

| 特性 | 传统异步 RL | XTuner "异步" |
|------|------------|---------------|
| **训推并行** | ✅ 是 | ❌ 否（串行交替） |
| **Partial Rollout** | ❓ 可选 | ✅ 支持（分段生成） |
| **Staleness Threshold** | ✅ 控制数据新鲜度 | ✅ 预分配并发任务 |
| **中断样本复用** | ❓ 可选 | ✅ 支持（_aborted_actions） |
| **权重同步** | 后台持续 | 显式同步点 |

---

## 十三、XTuner "异步" 的真正价值

### 13.1 Partial Rollout（分段生成）

解决 **超长回复超出上下文长度** 的问题：

```
正常情况：
  一次生成 8192 tokens → 可能超出 context_length

Partial Rollout：
  第 1 次：生成 2000 tokens (version=0)
  第 2 次：继续生成 2000 tokens (version=1)  
  第 3 次：继续生成 2000 tokens (version=2)
  第 4 次：继续生成 2000 tokens (version=3, 完成)
  
  总计：8000 tokens，但每次生成都在 context_length 内
```

### 13.2 Staleness Threshold（并发补偿）

解决 **延迟和失败补偿** 问题：

```python
# 预分配更多并发任务以补偿延迟/失败样本
data_concurrency = math.ceil(
    (1 + staleness_threshold) * target_batch_size
)
# 例如: staleness_threshold=0.2, batch=100 → 启动 120 个并发任务
```

### 13.3 中断样本复用

解决 **资源浪费** 问题：

```
Rollout 生成过程中被中断（如达到 target_batch_size）：
  
  传统做法：丢弃中断的样本
  
  XTuner 做法：
    1. 存入 _aborted_actions
    2. 下一个 epoch 优先采样这些样本继续生成
    3. 避免重复计算
```

---

## 十四、权重同步机制详解

### 14.1 核心代码位置

| 功能 | 文件路径 | 函数名 |
|------|----------|--------|
| **训练端权重更新入口** | `xtuner/v1/rl/base/controller.py` | `update_weights()` |
| **训练端权重提取** | `xtuner/v1/rl/base/worker.py` | `_update_weights_hf_generator()` |
| **分桶权重传输** | `xtuner/v1/rl/base/worker.py` | `request_update_params()` |
| **Rollout 端接收更新** | `xtuner/v1/ray/rollout/lmdeploy.py` | `onload_weights()` |

### 14.2 权重传输流程

```
TrainingWorker                          RolloutWorker
     │                                       │
     │ 1. 提取 HF 格式权重                    │
     │    _update_weights_hf_generator()     │
     │                                       │
     │ 2. 分桶序列化                          │
     │    bucket_size = 1GB                  │
     │                                       │
     │ 3. HTTP POST                          │
     │──────────────────────────────────────▶│
     │    /update_weights_from_tensor        │
     │                                       │
     │                              4. 接收并加载权重
     │                                       │
     │ 5. All-Gather 同步                    │
     │◀──────────────────────────────────────│
     │                                       │
```

---

## 十五、结论

### 15.1 命名澄清

**XTuner 的 "Async RL" 实际上是 "数据层面异步策略"，而非 "计算层面异步并行"**。

### 15.2 核心价值

| 特性 | 解决的问题 |
|------|-----------|
| **Partial Rollout** | 超长回复超出上下文限制 |
| **Staleness Threshold** | 并发任务补偿，提高吞吐 |
| **中断样本复用** | 避免资源浪费 |
| **多级存储** | 数据状态管理 |

### 15.3 与其他框架对比

| 框架 | 模式 | Staleness | 并行方式 |
|-----|------|----------|---------|
| **TRL GRPO** | Sync (BSP) | 0 | 串行 |
| **verl One-Step-Off** | One-step async | 1 | 部分并行 |
| **AReaL** | SSP | 可配置 | 有界异步 |
| **XTuner** | 数据层异步 | 用于并发补偿 | 串行交替 |

---

## 十六、为什么 XTuner 团队称之为"异步"

### 16.1 PR #1360 作者的定义

从 PR 描述可以看到，作者定义了 **4 种异步策略**：

| 策略 | 设置 | 核心特点 |
|------|------|---------|
| **同步策略** | `staleness_threshold=0`<br>`enable_partial_rollout=0` | 不预发送数据 |
| **异步 1** | `staleness_threshold=0.2`<br>`enable_partial_rollout=0` | 20% 数据预发送<br>暂停时**不保留**响应 |
| **异步 2** | + `tail_batch_candidate_steps=1` | 同上 + 过期队列管理 |
| **异步 3** | `staleness_threshold=0.2`<br>`enable_partial_rollout=1` | 20% 数据预发送<br>暂停时**保留并拼接**响应 |
| **异步 4** | + `tail_batch_candidate_steps=1` | 同上 + 过期队列管理 |

### 16.2 "异步"的三个维度

#### 1. 数据预发送 (Data Oversending)

```
同步模式:
  需要 100 个样本 → 启动 100 个任务 → 等待全部完成

异步模式 (staleness_threshold=0.2):
  需要 100 个样本 → 启动 120 个任务 → 只取前 100 个完成的
                              ↑
                        预发送 20% 额外任务
```

**为什么这样做？**
- 某些任务可能失败或被过滤（如全对/全错的样本）
- 预发送更多任务可以补偿这些损失
- 不需要等待重试，直接使用已完成的其他任务

#### 2. 中断样本的异步处理

```
同步模式:
  Rollout 被中断 → 样本被丢弃 → 下次重新开始

异步模式:
  Rollout 被中断 → 存入 _aborted_actions → 下次优先采样继续
                              ↑
                        保留状态，不丢弃
```

#### 3. Partial Rollout 的增量生成

```
同步模式 (enable_partial_rollout=0):
  被中断 → 下次从头开始生成，之前的工作白费

异步模式 (enable_partial_rollout=1):
  被中断 → 保留已生成的 response_ids
         → 下次从断点继续生成（增量拼接）
         → version 递增追踪
```

### 16.3 命名的逻辑

```
┌─────────────────────────────────────────────────────────────────────────┐
│                    传统同步模式                                           │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│   数据需求: 100 样本                                                     │
│   启动任务: 100 个                                                       │
│   失败处理: 等待重试                                                     │
│   中断处理: 从头开始                                                     │
│                                                                         │
│   特点：严格的同步等待，一个失败就阻塞                                     │
└─────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────┐
│                    XTuner "异步"模式                                     │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│   数据需求: 100 样本                                                     │
│   启动任务: 120 个 (staleness_threshold=0.2)                            │
│   失败处理: 使用其他已完成的任务，不阻塞                                   │
│   中断处理: 保留状态，增量继续 (enable_partial_rollout=1)                │
│                                                                         │
│   特点：宽松的异步调度，失败不影响整体进度                                 │
└─────────────────────────────────────────────────────────────────────────┘
```

### 16.4 与传统异步RL的本质区别

| 维度 | 传统异步 RL (A3C/IMPALA/verl) | XTuner "异步" |
|------|------------------------------|---------------|
| **并行方式** | 训练和推理并行执行 | **串行交替** |
| **异步层次** | 计算层面（不同组件并行） | **数据层面**（任务调度宽松） |
| **Staleness 含义** | 数据来自旧版本模型 | 预发送额外任务的比例 |
| **主要目标** | 提高 GPU 利用率 | 提高数据生成容错性 |

### 16.5 命名合理性总结

#### XTuner 的 "异步" 实际上是：

1. **任务调度的异步**：预发送额外任务，失败不阻塞
2. **状态恢复的异步**：中断样本保留状态，增量继续
3. **数据管理的异步**：支持过期样本队列和优先级采样

#### 它不是：

- 训练和推理的并行执行
- 传统意义上的 One-Step-Offset 或 SSP

#### 命名合理性的理解：

从 **"数据生成流程不再严格同步"** 的角度看，这个命名是合理的：
- 同步模式：严格等待每个样本完成
- 异步模式：宽松调度，失败可替换，中断可恢复

这更像是一种 **"容错式数据生成策略"**，但在工程实现上使用了异步编程模式（asyncio），所以团队称之为"异步"也是说得通的。