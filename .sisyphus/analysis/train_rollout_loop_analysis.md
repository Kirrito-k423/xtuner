# 训推逻辑循环分析

> 分析对象: XTuner V1 RL 框架的核心训练循环
> 
> 分析角度: 华为软件架构专家视角

---

## 一、核心文件位置

| 版本 | 文件路径 | 核心方法 |
|------|---------|---------|
| **新版 (PR #1556)** | `xtuner/v1/train/rl_colocate_trainer.py` | `fit()` |
| 旧版 | `xtuner/v1/train/rl_trainer.py` | `fit()` |

**推荐阅读新版**：`rl_colocate_trainer.py`，它使用了更模块化的设计，支持 AgentLoop 和异步策略。

---

## 二、核心循环概览

### 2.1 一句话总结

**Rollout → Offload/Onload → Train → Sync Weights → Evaluate**，循环往复。

### 2.2 时间线视角

```
时间线 ────────────────────────────────────────────────────────────────▶

Step 1:
  [Rollout (GPU推理)] ──▶ [Offload] ──▶ [Train (GPU训练)] ──▶ [Sync] ──▶ [Eval]
         │                                              │
         └────────── GPU 交替使用 ──────────────────────┘

Step 2:
  [Rollout (GPU推理)] ──▶ [Offload] ──▶ [Train (GPU训练)] ──▶ [Sync] ──▶ [Eval]

Step 3:
  [Rollout (GPU推理)] ──▶ [Offload] ──▶ [Train (GPU训练)] ──▶ [Sync] ──▶ [Eval]

...
```

---

## 三、核心代码（精简版）

### 3.1 主循环入口：`fit()`

```python
# xtuner/v1/train/rl_colocate_trainer.py

class RLColocateTrainer:
    def fit(self):
        """主训练循环"""
        self.logger.info("Start RL training")
        
        # 初始评估（可选）
        if self._enable_initial_evaluate and not self._debug_rollout:
            eval_batch = asyncio_run(
                self.eval_agent_loop_manager.produce_batch(
                    self.evaluator.eval_batch_size, rollout_step=0
                )
            )
            eval_metrics = self.evaluator.run(eval_batch)
            self.logger.info(f"Initial evaluate scores {eval_metrics}")

        # ========== 核心循环 ==========
        for rollout_idx in range(self._cur_step + 1, self._rollout_steps + 1):
            self.logger.info(f"Rollout {rollout_idx}/{self._rollout_steps} start")
            step_timer_dict = {}
            
            with timer("step", step_timer_dict):
                
                # ---------- Phase 1: Rollout ----------
                train_batch: list[list[RolloutState]] = asyncio_run(
                    self.agent_loop_manager.produce_batch(
                        self.global_batch_size, 
                        rollout_step=rollout_idx
                    )
                )
                self.logger.info(f"Generated {len(train_batch)} samples for training")
                
                if not self._debug_rollout:
                    # Offload 推理引擎，释放 GPU 内存
                    ray.get(self.rollout_controller.offload.remote())
                    
                    # ---------- Phase 2: Onload Train ----------
                    ray.get(self.train_controller.onload.remote(target="all"))
                    
                    # 准备训练数据
                    data_batches, data_info = self._prepare_train_data(
                        train_batch, self._train_worker_cfg.pack_max_length
                    )
                    
                    # ---------- Phase 3: Train ----------
                    workers_log_item = ray.get(
                        self.train_controller.fit.remote(
                            data_batches,
                            pack_max_length=self._train_worker_cfg.pack_max_length,
                            rollout_idx=rollout_idx,
                        )
                    )
                    
                    # ---------- Phase 4: Sync Weights ----------
                    self._sync_weights_and_save(rollout_idx, step_timer_dict)
                    
                    # ---------- Phase 5: Evaluate ----------
                    if self._enable_evaluate and rollout_idx % self._evaluate_step == 0:
                        eval_batch = asyncio_run(
                            self.eval_agent_loop_manager.produce_batch(
                                self.evaluator.eval_batch_size, 
                                rollout_step=rollout_idx
                            )
                        )
                        eval_metrics = self.evaluator.run(eval_batch)
            
            # 日志记录
            self._log_step(rollout_idx, step_timer_dict, rollout_info, train_log_info, eval_log_info)
            self._cur_step = rollout_idx
```

### 3.2 权重同步：`_sync_weights_and_save()`

```python
def _sync_weights_and_save(self, rollout_idx: int, step_timer_dict: dict):
    """同步权重到推理引擎"""
    
    # 1. Offload 优化器状态
    ray.get(self.train_controller.offload.remote(target="optimizer"))
    
    # 2. 绑定训练和推理的信息
    bind_train_rollout(
        train_controller=self.train_controller, 
        rollout_controller=self.rollout_controller
    )
    
    # 3. 加载权重到推理引擎
    ray.get(self.rollout_controller.onload_weights.remote())
    
    # 4. 执行权重同步
    ray.get(self.train_controller.update_weights.remote())
    self.logger.info("Model weights synchronized successfully.")
    
    # 5. Offload 训练模型，加载 KV Cache
    ray.get(self.train_controller.offload.remote(target="model"))
    ray.get(self.rollout_controller.onload_kvcache.remote())
```

---

## 四、五阶段详解

### Phase 1: Rollout（推理阶段）

**目标**：生成训练数据

**执行流程**：
```
agent_loop_manager.produce_batch(batch_size, rollout_step)
    │
    ├── AsyncProduceStrategy.produce_batch()
    │       │
    │       ├── 1. _process_leftover_samples()  # 处理遗留样本
    │       │
    │       ├── 2. 计算并发需求
    │       │       data_concurrency = (1 + over_sample_threshold) * batch_size
    │       │
    │       ├── 3. 初始下发任务
    │       │       for _ in range(data_concurrency):
    │       │           sampler.sample() → agent_loop.generate_group()
    │       │
    │       ├── 4. 循环收集样本
    │       │       while completed < batch_size:
    │       │           done_tasks = await asyncio.wait(pending_tasks)
    │       │           buffer.put(done_tasks)
    │       │
    │       └── 5. _cleanup_pending_tasks()  # 清理未完成任务
    │
    └── replay_buffer.get(batch_size, Status.COMPLETED)
```

**关键点**：
- GPU 用于推理
- 支持异步并发任务
- 支持 Partial Rollout（中断续写）

### Phase 2: Offload/Onload（内存切换）

**目标**：释放推理引擎内存，加载训练模型

**执行流程**：
```
rollout_controller.offload()     # 推理引擎卸载到 CPU
    │
    ▼
train_controller.onload("all")   # 训练模型加载到 GPU
```

**内存变化**：
```
Before Rollout:
  GPU: [Train Model (offloaded)]
  
During Rollout:
  GPU: [Rollout Engine] [KV Cache]
  
After Rollout, Before Train:
  GPU: [Train Model] [Optimizer States]
```

### Phase 3: Train（训练阶段）

**目标**：更新模型参数

**执行流程**：
```
_prepare_train_data(train_batch, pack_max_length)
    │
    ├── 遍历每个 group
    │       ├── 提取 prompt_ids, response_ids
    │       ├── 计算 advantage = (reward - mean) / std
    │       ├── 构建 input_ids, shifted_labels
    │       └── 封装成 data_dict
    │
    └── 返回 data_batches

train_controller.fit(data_batches, pack_max_length, rollout_idx)
    │
    ├── 遍历每个 mini-batch
    │       ├── forward()
    │       ├── compute_loss()
    │       ├── backward()
    │       └── optimizer_step()
    │
    └── 返回 workers_log_item
```

**关键点**：
- GPU 用于训练
- 支持 GRPO/PPO 等算法
- 记录训练指标

### Phase 4: Sync Weights（权重同步）

**目标**：将更新后的权重同步到推理引擎

**执行流程**：
```
train_controller.offload("optimizer")    # 卸载优化器
    │
    ▼
bind_train_rollout(train_ctl, rollout_ctl)  # 绑定信息
    │
    ▼
rollout_controller.onload_weights()      # 加载权重
    │
    ▼
train_controller.update_weights()        # 执行同步
    │
    ▼
train_controller.offload("model")        # 卸载训练模型
rollout_controller.onload_kvcache()      # 加载 KV Cache
```

**关键点**：
- 权重同步是同步操作
- 训练模型和推理引擎共享同一组 GPU
- 需要精细的内存管理

### Phase 5: Evaluate（评估阶段）

**目标**：评估模型性能

**执行流程**：
```
eval_agent_loop_manager.produce_batch(eval_batch_size)
    │
    ▼
evaluator.run(eval_batch)
    │
    ├── 计算指标 (accuracy, reward, etc.)
    │
    └── 返回 eval_metrics
```

**关键点**：
- 可选阶段
- 使用独立的 eval_agent_loop_manager
- 支持定期评估（每 `evaluate_step` 步）

---

## 五、组件交互图

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                              RLColocateTrainer                              │
│                                                                             │
│   fit() 主循环                                                              │
│   │                                                                         │
│   │  ┌─────────────────────────────────────────────────────────────────┐   │
│   ├──▶│ Phase 1: Rollout                                                │   │
│   │   │                                                                 │   │
│   │   │   AgentLoopManager.produce_batch()                              │   │
│   │   │       │                                                         │   │
│   │   │       ├── Sampler.sample() ──▶ Dataloader / ReplayBuffer        │   │
│   │   │       │                                                         │   │
│   │   │       └── AgentLoop.generate_sample()                           │   │
│   │   │               │                                                 │   │
│   │   │               └── RolloutController.generate() ──▶ LLM推理      │   │
│   │   │                                                                 │   │
│   │   └─────────────────────────────────────────────────────────────────┘   │
│   │                                                                         │
│   │  ┌─────────────────────────────────────────────────────────────────┐   │
│   ├──▶│ Phase 2: Offload/Onload                                         │   │
│   │   │                                                                 │   │
│   │   │   RolloutController.offload()  ──▶ GPU 释放                     │   │
│   │   │   TrainController.onload()     ──▶ GPU 加载                     │   │
│   │   │                                                                 │   │
│   │   └─────────────────────────────────────────────────────────────────┘   │
│   │                                                                         │
│   │  ┌─────────────────────────────────────────────────────────────────┐   │
│   ├──▶│ Phase 3: Train                                                  │   │
│   │   │                                                                 │   │
│   │   │   _prepare_train_data() ──▶ data_batches                        │   │
│   │   │   TrainController.fit(data_batches)                             │   │
│   │   │       │                                                         │   │
│   │   │       └── TrainingWorker.fit() ──▶ GPU 训练                     │   │
│   │   │                                                                 │   │
│   │   └─────────────────────────────────────────────────────────────────┘   │
│   │                                                                         │
│   │  ┌─────────────────────────────────────────────────────────────────┐   │
│   ├──▶│ Phase 4: Sync Weights                                           │   │
│   │   │                                                                 │   │
│   │   │   TrainController.offload("optimizer")                          │   │
│   │   │   RolloutController.onload_weights()                            │   │
│   │   │   TrainController.update_weights()  ──▶ 权重同步                 │   │
│   │   │   TrainController.offload("model")                              │   │
│   │   │   RolloutController.onload_kvcache()                            │   │
│   │   │                                                                 │   │
│   │   └─────────────────────────────────────────────────────────────────┘   │
│   │                                                                         │
│   │  ┌─────────────────────────────────────────────────────────────────┐   │
│   └──▶│ Phase 5: Evaluate (可选)                                        │   │
│   │   │                                                                 │   │
│   │   │   EvalAgentLoopManager.produce_batch()                          │   │
│   │   │   Evaluator.run()  ──▶ eval_metrics                             │   │
│   │   │                                                                 │   │
│   │   └─────────────────────────────────────────────────────────────────┘   │
│   │                                                                         │
│   └──▶ 下一个 rollout_idx                                                  │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 六、关键数据结构

### 6.1 RolloutState

```python
class RolloutState:
    # 输入
    message: list[dict]          # 对话消息
    prompt_ids: list[int]        # Prompt token IDs
    tokens: list[int]            # 实际输入 tokens (prompt + partial response)
    
    # 输出
    response: str                # 生成的文本
    response_ids: list[int]      # 生成的 token IDs
    logprobs: list[float]        # 每个 token 的 log probability
    
    # 状态
    uid: int                     # 唯一标识
    status: Status               # COMPLETED / ABORTED / EXPIRED / FAILED
    seq_staleness: int           # 陈旧度
    
    # 奖励
    reward: dict                 # {"score": float, ...}
```

### 6.2 TrainInfo

```python
class TrainInfo(TypedDict):
    data_info: dict[str, float]       # 数据统计
    workers_log_item: list[WorkerLogItem]  # 训练日志
```

---

## 七、内存管理策略

### 7.1 同卡部署的内存挑战

由于训练和推理共享同一组 GPU，需要精细的内存管理：

```
GPU 内存分配时序:

初始化:
  GPU: [Train Model] [Optimizer]
  
Rollout 阶段:
  GPU: [Rollout Engine] [KV Cache]
  CPU: [Train Model] [Optimizer]
  
Train 阶段:
  GPU: [Train Model] [Optimizer]
  CPU: [Rollout Engine] [KV Cache]
  
Sync 阶段:
  GPU: [Train Model] [Optimizer] → [Rollout Engine] [KV Cache]
```

### 7.2 Offload/Onload 操作

```python
# Offload: 从 GPU 移到 CPU
rollout_controller.offload()      # 推理引擎 → CPU
train_controller.offload("all")   # 训练模型 + 优化器 → CPU
train_controller.offload("model") # 仅训练模型 → CPU
train_controller.offload("optimizer")  # 仅优化器 → CPU

# Onload: 从 CPU 移到 GPU
train_controller.onload("all")    # 训练模型 + 优化器 → GPU
rollout_controller.onload_weights()  # 权重 → GPU
rollout_controller.onload_kvcache()  # KV Cache → GPU
```

---

## 八、新旧版本对比

| 方面 | 旧版 `rl_trainer.py` | 新版 `rl_colocate_trainer.py` |
|------|---------------------|------------------------------|
| 架构 | DataFlow + Environment | AgentLoopManager + AgentLoop |
| Rollout | `DataFlow.run()` | `produce_batch()` |
| 异步 | 通过 DataFlow 配置 | `AsyncProduceStrategy` |
| Agent | 不支持 | 支持 `AgentLoop` 多轮交互 |
| 模块化 | 较重 | 更轻量，组件化 |
| 代码行数 | ~1000 行 | ~600 行 |

---

## 九、总结

### 9.1 核心循环本质

```
for step in range(rollout_steps):
    Rollout  →  Offload  →  Train  →  Sync  →  Evaluate
       │                           │
       └───── GPU 交替使用 ─────────┘
```

### 9.2 关键文件清单

| 功能 | 文件 | 类/方法 |
|------|------|--------|
| 主循环 | `rl_colocate_trainer.py` | `RLColocateTrainer.fit()` |
| Rollout 管理 | `agent_loop_manager.py` | `AgentLoopManager.produce_batch()` |
| 异步策略 | `producer.py` | `AsyncProduceStrategy.produce_batch()` |
| Agent 循环 | `agent_loop.py` | `AgentLoop.generate_sample()` |
| 训练执行 | `rl/trainer/worker.py` | `TrainingWorker.fit()` |
| 权重同步 | `rl_colocate_trainer.py` | `_sync_weights_and_save()` |

### 9.3 设计亮点

1. **组件化设计**：Trainer 只负责协调，具体逻辑下沉到组件
2. **内存管理**：精细的 offload/onload 控制
3. **异步支持**：通过 `AsyncProduceStrategy` 实现数据流异步
4. **Agent 扩展**：`AgentLoop` 抽象层支持多轮交互
5. **可配置性**：所有组件通过 Config 类配置