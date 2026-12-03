**nano-vllm 技术文档**

# 1. 项目概览

## 1.1 系统定位

nano-vllm 是一个面向大语言模型（LLM）推理场景的轻量级高性能推理引擎。它解决的核心问题是：如何在有限的 GPU 显存下，以尽可能高的吞吐量和尽可能低的延迟，将用户提交的 prompt 批量转化为模型生成的文本。与直接使用 HuggingFace `transformers` 逐请求推理相比，nano-vllm 通过**连续批处理（Continuous Batching）**、**PagedAttention KV Cache**、**前缀哈希缓存复用**、**Chunked Prefill**、**抢占式调度**、**CUDA Graph** 与**张量并行**等一系列系统级优化，将 GPU 利用率与吞吐量提升到接近生产级推理框架的水平。

在整体架构中，nano-vllm 扮演"推理执行层"的角色：向上通过 `LLM` 类（继承自 `LLMEngine`）暴露简洁的批量生成接口，向下依赖 PyTorch、FlashAttention、Triton 等底层算子库完成实际张量计算，横向通过全局 `Context` 单例在引擎与模型层之间传递 PagedAttention 元数据。它既是一个可独立运行的推理库，也是理解 vLLM 类推理引擎内部机制的参考实现。

与同类方案相比，nano-vllm 的差异与取舍在于：**以极简代码换取可读性与可研究性**。它没有引入复杂的分布式调度框架、多级缓存或服务化组件，而是聚焦于推理引擎最核心的几项机制——调度器、块管理器、模型运行器与并行层——并用约千行 Python 代码完整实现。这种取舍使得它牺牲了生产环境所需的日志、监控、显式异常体系与多模型管理能力（模块文档明确指出"未使用 logging 模块"、"未定义自定义异常"），但换来了清晰的架构边界与极低的学习曲线，非常适合作为研究、教学与二次开发的起点。

## 1.2 核心交互

```plantuml
@startuml
skinparam defaultFontName "Microsoft YaHei"
skinparam componentStyle rectangle

actor "用户 / 调用方" as User

package "nano-vllm" {
  [LLM / LLMEngine] as Engine
  [Scheduler + BlockManager] as Sched
  [ModelRunner] as Runner
  [Qwen3 模型 + Layers] as Model
}

cloud "HuggingFace 模型目录" as HF
cloud "GPU / CUDA Runtime" as GPU
cloud "第三方算子库" as Ops

User --> Engine : Python SDK 调用\nLLM(model).generate(prompts, sp)
Engine --> Sched : 函数调用\nschedule() / postprocess()
Engine --> Runner : 函数调用 / 共享内存 RPC\ncall("run", seqs, is_prefill)
Runner --> Model : 函数调用\nforward() / compute_logits()
Model --> Ops : 函数调用\nflash_attn / triton kernel
Runner --> GPU : CUDA API\nCUDA Graph / NCCL
Engine --> HF : 文件读取\nAutoConfig / AutoTokenizer / safetensors
@enduml
```

最关键的交互约束是：**引擎主循环是同步阻塞的**，每次 `step()` 都会阻塞等待 GPU 完成前向与采样；同时，**张量并行通过 `multiprocessing` + `SharedMemory` 实现主从式 RPC**，非 0 号 rank 在 `loop()` 中阻塞等待主进程广播的方法名与参数，因此所有跨进程调用必须可 pickle 序列化（`Sequence` 通过 `__getstate__`/`__setstate__` 做了针对性优化）。

## 1.3 技术栈

| 技术/框架 | 类型 | 用途说明 |
|-----------|------|----------|
| Python | 编程语言 | 项目主语言，全部引擎与模型代码均以 Python 实现 |
| PyTorch | 深度学习框架 | 张量计算、CUDA Graph 捕获、`torch.distributed` NCCL 通信、`torch.compile` 图编译 |
| transformers | 第三方库 | `AutoConfig`/`AutoTokenizer` 读取 HuggingFace 模型配置与分词，`Qwen3Config` 提供模型超参数 |
| flash_attn | 第三方算子库 | `flash_attn_varlen_func`（Prefill）与 `flash_attn_with_kvcache`（Decode），注意力性能核心来源 |
| Triton | 第三方算子库 | 编写 `store_kvcache_kernel`，实现 KV Cache 的高效散射写入 |
| safetensors | 第三方库 | 安全张量格式，用于模型权重加载 |
| xxhash | 第三方库 | 高性能哈希，用于 KV Cache 块级前缀哈希计算 |
| numpy | 第三方库 | 用于 token 序列的快速字节序列化（前缀哈希输入） |
| tqdm | 第三方库 | 生成进度条与 Prefill/Decode 吞吐量展示 |

# 2. 功能清单

| 功能名称 | 所属模块 | 功能说明 | 优先级 |
|----------|----------|----------|--------|
| 批量文本生成 | 推理引擎与运行时 | 接收 prompt 列表与采样参数，循环调度推理并返回生成文本与 token id | 高 |
| 两阶段调度 | 推理引擎与运行时 | Prefill 优先、Decode 次之，双约束下决定每步执行哪些序列 | 高 |
| Paged KV Cache 管理 | 推理引擎与运行时 | 基于块池与前缀哈希分配/回收 KV Cache，支持跨请求复用 | 高 |
| 模型前向推理 | 模型与神经网络层 | 从 input_ids 经嵌入、N 层 Transformer、归一化到 logits 的完整前向 | 高 |
| 张量并行推理 | 推理引擎与运行时 | 通过多进程 + 共享内存 RPC 将模型切分到多卡并行前向 | 高 |
| FlashAttention 双路径注意力 | 模型与神经网络层 | Prefill 用 varlen kernel、Decode 用 kvcache kernel 计算注意力 | 高 |
| 前缀缓存复用 | 推理引擎与运行时 | 多请求共享相同前缀时复用已计算 KV Cache，避免重复计算 | 中 |
| Chunked Prefill | 推理引擎与运行时 | 长 prompt 超过批处理上限时分多次 Prefill 完成 | 中 |
| 抢占式调度 | 推理引擎与运行时 | 显存不足时将运行中序列回退到 waiting 并释放 KV Cache | 中 |
| CUDA Graph 加速 | 推理引擎与运行时 | 将 Decode 阶段计算图捕获为 CUDA Graph，降低 kernel launch 开销 | 中 |
| 动态 KV Cache 分配 | 推理引擎与运行时 | 按 GPU 剩余显存动态计算可分配块数，避免 OOM | 中 |
| 随机采样 | 模型与神经网络层 | 基于 Gumbel-Max 技巧按温度缩放从 logits 采样 token | 中 |
| 权重加载 | 推理引擎与运行时 | 从 safetensors 加载权重，支持 packed modules 映射与分片加载 | 中 |
| 吞吐量基准测试 | 推理引擎与运行时 | 提供 bench.py 脚本测量 Prefill/Decode 吞吐量 | 低 |
| 最小可运行示例 | 推理引擎与运行时 | 提供 example.py 展示基本用法 | 低 |

# 3. 实现模型

## 3.1 上下文视图

```plantuml
@startuml
skinparam defaultFontName "Microsoft YaHei"
skinparam componentStyle rectangle

actor "用户 / 调用方" as User

rectangle "nano-vllm 系统边界" {
  package "推理引擎与运行时" {
    [LLM / LLMEngine\n(对外生成接口)] as Engine
    [Scheduler\n(两阶段调度)] as Sched
    [BlockManager\n(Paged KV Cache)] as BM
    [ModelRunner\n(执行/TP/CUDA Graph)] as Runner
    [Context\n(全局推理上下文)] as Ctx
    [loader\n(权重加载)] as Loader
  }
  package "模型与神经网络层" {
    [Qwen3ForCausalLM\n(模型组装)] as Qwen
    [Layers\n(并行线性/注意力/RoPE/采样)] as Layers
  }
}

cloud "HuggingFace 模型目录" as HF
cloud "GPU / CUDA Runtime" as GPU
cloud "flash_attn / triton" as Ops

User --> Engine : Python SDK
Engine --> Sched : 函数调用
Engine --> Runner : 函数调用 / 共享内存 RPC
Sched --> BM : 函数调用
Runner --> Qwen : 函数调用
Runner --> Ctx : set_context / reset_context
Qwen --> Layers : 函数调用
Layers --> Ctx : get_context
Layers --> Ops : 函数调用
Runner --> GPU : CUDA / NCCL
Loader --> HF : safetensors 读取
Engine --> HF : AutoConfig / AutoTokenizer
@enduml
```

系统边界划定的依据是**"推理执行"这一核心职责**：边界内只包含完成一次推理所需的调度、缓存、执行、模型与算子组件；边界外则是用户（调用方）、模型文件来源（HuggingFace 目录）、GPU 运行时与底层算子库。这一划分使得引擎可以独立演进——例如新增模型只需在模型层扩展，而不影响调度与执行层；替换算子库只需修改 `layers/attention.py`，而不影响上层逻辑。核心设计决策是**通过全局 `Context` 单例解耦"数据准备"与"模型计算"**：`ModelRunner` 负责写入 `slot_mapping`、`block_tables` 等元数据，模型层通过 `get_context()` 读取，避免了层层显式传参。

## 3.2 组件架构

```plantuml
@startuml
skinparam defaultFontName "Microsoft YaHei"
skinparam componentStyle rectangle

package "接入层" {
  [LLM / LLMEngine\n(生成主循环)] as Engine
}

package "调度层" {
  [Scheduler\n(Prefill/Decode 决策)] as Sched
  [BlockManager\n(块分配/前缀哈希)] as BM
  [Sequence\n(请求状态载体)] as Seq
}

package "执行层" {
  [ModelRunner\n(张量准备/前向/采样)] as Runner
}

package "模型层" {
  [Qwen3ForCausalLM\n(Transformer 组装)] as Qwen
}

package "算子层" {
  [Linear / RMSNorm / RoPE\n/ Attention / Embed / Sampler] as Layers
}

package "工具层" {
  [Context\n(全局上下文单例)] as Ctx
  [loader\n(safetensors 加载)] as Loader
}

database "GPU 显存\n(KV Cache / 权重)" as GPU
file "safetensors 权重文件" as FS

Engine --> Sched : 函数调用
Engine --> Runner : 函数调用 / 共享内存 RPC
Sched --> BM : 函数调用
Sched --> Seq : 读写状态
BM --> Seq : 读写 block_table
Runner --> Seq : 读取字段
Runner --> Qwen : 函数调用
Runner --> Ctx : set_context
Runner --> Loader : 函数调用
Qwen --> Layers : 函数调用
Layers --> Ctx : get_context
Runner --> GPU : CUDA / NCCL
Loader --> FS : 文件读取
@enduml
```

关键架构决策说明：

1. **分层解耦：调度与执行分离**。`Scheduler` 只做"决策"（哪些序列、多少 token），`ModelRunner` 只做"执行"（张量准备、前向、采样），二者通过 `Sequence` 对象共享状态。这样调度算法（如 Chunked Prefill、抢占）的演进不会影响执行逻辑，执行优化（如 CUDA Graph）也不会污染调度代码，符合单一职责原则。

2. **资源账本独立：BlockManager 作为调度器的资源视图**。`BlockManager` 维护 `free_block_ids`/`used_block_ids` 与 `hash_to_block_id` 前缀哈希表，`Scheduler` 在 Prefill 阶段调用 `can_allocate`/`allocate`、在 Decode 阶段调用 `can_append`/`may_append`。将"资源管理"从"调度决策"中剥离，使得前缀缓存复用、引用计数回收等复杂逻辑被封装在块管理器内部，调度器只需关心"能否分配"这一布尔/整数结果。

3. **上下文单例：以全局状态换取零传参开销**。`Context` 作为全局单例承载 `is_prefill`、`cu_seqlens_q/k`、`slot_mapping`、`block_tables` 等运行时信息，模型层通过 `get_context()` 直接读取。这一决策牺牲了可测试性与并发安全性（模块文档明确指出"全局状态不利于测试与并发"），但换来了模型层与执行层之间的彻底解耦——模型层无需感知引擎如何准备数据，只需按约定读取上下文。由于推理引擎是单线程主循环，这一取舍是可接受的。

## 3.3 推理引擎与运行时 (Inference Engine & Runtime) 模块实现设计文档

### 3.3.1 模块介绍

**推理引擎与运行时**（Inference Engine & Runtime）是 `nano-vLLM` 项目的核心执行层，负责将用户提交的文本/Token 序列转化为模型推理任务，并在 GPU 上高效调度执行，最终返回生成结果。该模块是整个系统的"心脏"，承载了从请求接收、批处理调度、KV Cache 管理、模型前向计算、采样解码到结果返回的全链路。

**模块定位**：位于系统架构的中层，向上通过 `LLM` 类（[llm.py](./nanovllm/llm.py)）暴露简洁的生成接口，向下依赖 `nanovllm.models`、`nanovllm.layers` 等模型层组件完成实际计算。同时通过 `nanovllm.utils` 提供上下文管理与权重加载等横切能力。

**主要职责**：
- **请求生命周期管理**：接收 prompt，构造 `Sequence` 对象，管理其从 `WAITING` → `RUNNING` → `FINISHED` 的状态迁移。
- **批处理调度**：通过 `Scheduler` 实现 Prefill/Decode 两阶段调度，支持 Chunked Prefill、抢占（Preemption）等高级特性。
- **KV Cache 管理**：通过 `BlockManager` 实现基于哈希前缀缓存的 Paged KV Cache 分配与回收。
- **模型执行**：通过 `ModelRunner` 完成张量并行、CUDA Graph 捕获、KV Cache 布局、Prefill/Decode 数据准备与采样。
- **运行时上下文**：通过 `context.py` 提供全局的推理上下文（cu_seqlens、slot_mapping 等）。

**模块路径**：`nanovllm/engine`、`nanovllm/utils`


### 3.3.2 功能描述

- **配置管理**：解析并校验模型路径、批处理上限、KV Cache 块大小、张量并行度等参数，并自动从 HuggingFace 配置中读取 `max_position_embeddings` 进行裁剪。实现位置：[config.py:L7-L24](nanovllm%2Fengine%2Fnanovllm%2Fconfig.py#L7-L24&isFile=true)。

- **采样参数封装**：定义 `SamplingParams` 数据类，封装 `temperature`、`max_tokens`、`ignore_eos` 等采样控制参数，并在构造时断言禁止贪心采样（`temperature > 1e-10`）。实现位置：[sampling_params.py:L5-L12](nanovllm%2Fengine%2Fnanovllm%2Fsampling_params.py#L5-L12&isFile=true)。

- **序列抽象**：`Sequence` 类封装单条请求的 token 序列、状态、KV Cache 块表、缓存进度等，并提供 `block()`、`append_token()`、`num_blocks` 等便捷访问器。实现位置：[sequence.py:L13-L88](nanovllm%2Fengine%2Fnanovllm%2Fengine%2Fsequence.py#L13-L88&isFile=true)。

- **KV Cache 块管理**：`BlockManager` 实现基于 xxhash 的前缀哈希缓存，支持 `can_allocate`/`allocate`/`deallocate`/`can_append`/`may_append`/`hash_blocks` 等操作，实现跨请求的 KV 复用。实现位置：[block_manager.py:L25-L118](nanovllm%2Fengine%2Fnanovllm%2Fengine%2Fblock_manager.py#L25-L118&isFile=true)。

- **批处理调度**：`Scheduler` 实现 Prefill 优先、Decode 次之的两阶段调度策略，支持 Chunked Prefill（仅对首个序列允许分块）、抢占式回收（`preempt`）以及 `max_num_seqs`/`max_num_batched_tokens` 双约束。实现位置：[scheduler.py:L25-L62](nanovllm%2Fengine%2Fnanovllm%2Fengine%2Fscheduler.py#L25-L62&isFile=true)。

- **模型执行与张量并行**：`ModelRunner` 负责模型加载、KV Cache 显存分配、CUDA Graph 捕获、Prefill/Decode 数据准备、采样执行，并通过 `multiprocessing` + `SharedMemory` 实现多卡张量并行。实现位置：[model_runner.py:L14-L217](nanovllm%2Fengine%2Fnanovllm%2Fengine%2Fmodel_runner.py#L14-L217&isFile=true)。

- **推理上下文管理**：`context.py` 提供全局单例 `Context`，承载 `is_prefill`、`cu_seqlens_q/k`、`slot_mapping`、`context_lens`、`block_tables` 等运行时信息，供模型层读取。实现位置：[context.py:L5-L26](nanovllm%2Fengine%2Fnanovllm%2Futils%2Fcontext.py#L5-L26&isFile=true)。

- **权重加载**：`load_model` 从 safetensors 文件加载权重，支持 packed modules（如 QKV 融合）的映射与分片加载。实现位置：[loader.py:L12-L26](nanovllm%2Fengine%2Fnanovllm%2Futils%2Floader.py#L12-L26&isFile=true)。

- **对外生成接口**：`LLMEngine.generate` 提供批量生成能力，支持 tqdm 进度条、Prefill/Decode 吞吐量统计，并返回 `{"text", "token_ids"}` 结构。实现位置：[llm_engine.py:L58-L80](nanovllm%2Fengine%2Fnanovllm%2Fengine%2Fllm_engine.py#L58-L80&isFile=true)。

- **基准测试与示例**：`bench.py` 提供吞吐量基准测试，`example.py` 提供最小可运行示例。实现位置：[bench.py:L1-L31](nanovllm%2Fengine%2Fbench.py#L1-L31&isFile=true)、[example.py:L1-L31](nanovllm%2Fengine%2Fbench.py#L1-L31&isFile=true)。


### 3.3.3 模块的文件夹详细结构及功能介绍

```
nanovllm/
├── __init__.py                 # 包入口，导出 LLM 与 SamplingParams
├── config.py                   # Config 数据类：全局配置与校验
├── llm.py                      # LLM 类：LLMEngine 的别名封装
├── sampling_params.py          # SamplingParams 数据类：采样参数
├── engine/                     # 推理引擎核心目录
│   ├── block_manager.py        # Block/BlockManager：Paged KV Cache 与前缀哈希缓存
│   ├── llm_engine.py           # LLMEngine：对外生成接口与主循环
│   ├── model_runner.py         # ModelRunner：模型执行、张量并行、CUDA Graph
│   ├── scheduler.py            # Scheduler：Prefill/Decode 两阶段调度
│   └── sequence.py             # Sequence/SequenceStatus：请求序列抽象
└── utils/                      # 运行时工具目录
    ├── context.py              # Context：全局推理上下文（单例）
    └── loader.py               # load_model：safetensors 权重加载

bench.py                        # 吞吐量基准测试脚本（项目根）
example.py                      # 最小可运行示例脚本（项目根）
```

**目录功能总结**：

- **`nanovllm/engine/`**：引擎核心目录，包含调度、执行、KV Cache 管理、序列抽象四大子系统，是模块的主体。
- **`nanovllm/utils/`**：横切工具目录，提供全局上下文（`context.py`）与权重加载（`loader.py`），被 `engine` 与 `models` 共同依赖。
- **根目录脚本**：`bench.py` 与 `example.py` 是面向用户的使用入口，不参与引擎内部逻辑。


### 3.3.4 架构与设计图谱

#### 3.3.4.1 类图 (Class Diagram)

```plantuml
@startuml
skinparam classAttributeIconSize 0
skinparam defaultFontName "Microsoft YaHei"

class Config {
  +model: str
  +max_num_batched_tokens: int
  +max_num_seqs: int
  +max_model_len: int
  +gpu_memory_utilization: float
  +tensor_parallel_size: int
  +enforce_eager: bool
  +hf_config: AutoConfig
  +eos: int
  +kvcache_block_size: int
  +num_kvcache_blocks: int
  +__post_init__(): void
}

class SamplingParams {
  +temperature: float
  +max_tokens: int
  +ignore_eos: bool
  +__post_init__(): void
}

class SequenceStatus {
  <<enumeration>>
  WAITING
  RUNNING
  FINISHED
}

class Sequence {
  +block_size: int
  +counter: count
  +seq_id: int
  +status: SequenceStatus
  +token_ids: list[int]
  +last_token: int
  +num_tokens: int
  +num_prompt_tokens: int
  +num_cached_tokens: int
  +num_scheduled_tokens: int
  +is_prefill: bool
  +block_table: list[int]
  +temperature: float
  +max_tokens: int
  +ignore_eos: bool
  +__init__(token_ids: list[int], sampling_params: SamplingParams): void
  +__len__(): int
  +__getitem__(key: int): int
  +is_finished(): bool
  +num_completion_tokens(): int
  +prompt_token_ids(): list[int]
  +completion_token_ids(): list[int]
  +num_blocks(): int
  +last_block_num_tokens(): int
  +block(i: int): list[int]
  +append_token(token_id: int): void
  +__getstate__(): tuple
  +__setstate__(state: tuple): void
}

class Block {
  +block_id: int
  +ref_count: int
  +hash: int
  +token_ids: list[int]
  +__init__(block_id: int): void
  +update(hash: int, token_ids: list[int]): void
  +reset(): void
}

class BlockManager {
  +block_size: int
  +blocks: list[Block]
  +hash_to_block_id: dict[int,int]
  +free_block_ids: deque[int]
  +used_block_ids: set[int]
  +__init__(num_blocks: int, block_size: int): void
  +compute_hash(token_ids: list[int], prefix: int): int
  +can_allocate(seq: Sequence): int
  +allocate(seq: Sequence, num_cached_blocks: int): void
  +deallocate(seq: Sequence): void
  +can_append(seq: Sequence): bool
  +may_append(seq: Sequence): void
  +hash_blocks(seq: Sequence): void
}

class Scheduler {
  +max_num_seqs: int
  +max_num_batched_tokens: int
  +eos: int
  +block_size: int
  +block_manager: BlockManager
  +waiting: deque[Sequence]
  +running: deque[Sequence]
  +__init__(config: Config): void
  +is_finished(): bool
  +add(seq: Sequence): void
  +schedule(): tuple[list[Sequence], bool]
  +preempt(seq: Sequence): void
  +postprocess(seqs: list[Sequence], token_ids: list[int], is_prefill: bool): void
}

class ModelRunner {
  +config: Config
  +block_size: int
  +enforce_eager: bool
  +world_size: int
  +rank: int
  +event: Event
  +model: Qwen3ForCausalLM
  +sampler: Sampler
  +kv_cache: Tensor
  +graphs: dict
  +graph_vars: dict
  +__init__(config: Config, rank: int, event: Event): void
  +exit(): void
  +loop(): void
  +read_shm(): tuple
  +write_shm(method_name: str, *args): void
  +call(method_name: str, *args): any
  +warmup_model(): void
  +allocate_kv_cache(): void
  +prepare_block_tables(seqs: list[Sequence]): Tensor
  +prepare_prefill(seqs: list[Sequence]): tuple
  +prepare_decode(seqs: list[Sequence]): tuple
  +prepare_sample(seqs: list[Sequence]): Tensor
  +run_model(input_ids: Tensor, positions: Tensor, is_prefill: bool): Tensor
  +run(seqs: list[Sequence], is_prefill: bool): list[int]
  +capture_cudagraph(): void
}

class LLMEngine {
  +ps: list[Process]
  +events: list[Event]
  +model_runner: ModelRunner
  +tokenizer: AutoTokenizer
  +scheduler: Scheduler
  +__init__(model: str, **kwargs): void
  +exit(): void
  +add_request(prompt: str|list[int], sampling_params: SamplingParams): void
  +step(): tuple
  +is_finished(): bool
  +generate(prompts: list, sampling_params: SamplingParams|list, use_tqdm: bool): list[dict]
}

class LLM {
}

class Context {
  +is_prefill: bool
  +cu_seqlens_q: Tensor
  +cu_seqlens_k: Tensor
  +max_seqlen_q: int
  +max_seqlen_k: int
  +slot_mapping: Tensor
  +context_lens: Tensor
  +block_tables: Tensor
}

LLM --|> LLMEngine
LLMEngine *-- ModelRunner
LLMEngine *-- Scheduler
LLMEngine *-- Config
LLMEngine ..> SamplingParams
Scheduler *-- BlockManager
Scheduler o-- Sequence
BlockManager *-- Block
BlockManager ..> Sequence
Sequence ..> SamplingParams
Sequence ..> SequenceStatus
ModelRunner ..> Sequence
ModelRunner ..> Context
ModelRunner ..> Config
@enduml
```

**类关系分析**：

- **继承关系**：`LLM` 直接继承 `LLMEngine`（[llm.py:L4-L5](nanovllm%2Fengine%2Fnanovllm%2Fllm.py#L4-L5&isFile=true)），采用"空子类"模式，将 `LLMEngine` 作为内部实现，`LLM` 作为对外品牌名。这体现了**开闭原则**——未来若需替换引擎实现，只需修改 `LLM` 的父类。
- **组合关系**：`LLMEngine` 组合 `ModelRunner` 与 `Scheduler`（[llm_engine.py:L16-L33](nanovllm%2Fengine%2Fnanovllm%2Fengine%2Fllm_engine.py#L16-L33&isFile=true)），二者生命周期与引擎一致；`Scheduler` 组合 `BlockManager`（[scheduler.py:L9-L17](nanovllm%2Fengine%2Fnanovllm%2Fengine%2Fllm_engine.py#L16-L33&isFile=true)），`BlockManager` 组合 `Block`（[block_manager.py:L27-L32](nanovllm%2Fengine%2Fnanovllm%2Fengine%2Fllm_engine.py#L16-L33&isFile=true)）。
- **聚合关系**：`Scheduler` 聚合 `Sequence`（通过 `waiting`/`running` 双端队列持有，但 `Sequence` 由外部创建）。
- **依赖关系**：`ModelRunner` 依赖 `Context`（通过 `set_context`/`get_context` 全局单例），`Sequence` 依赖 `SamplingParams` 提取采样参数。
- **单一职责**：`Sequence` 只负责序列状态，`BlockManager` 只负责块分配，`Scheduler` 只负责调度决策，`ModelRunner` 只负责执行——职责边界清晰。

**方法清单表格**（针对 public 方法 ≥ 5 的类）：

| 类名 | 方法签名 | 功能简述 | 所在文件 |
|------|----------|----------|----------|
| LLMEngine | `__init__(model: str, **kwargs): void` | 初始化引擎、启动 TP 子进程、加载 tokenizer | [llm_engine.py](nanovllm%2Fengine%2Fnanovllm%2Fengine%2Fllm_engine.py&isFile=true) |
| LLMEngine | `exit(): void` | 关闭子进程、释放资源 | [llm_engine.py](nanovllm%2Fengine%2Fnanovllm%2Fengine%2Fllm_engine.py&isFile=true) |
| LLMEngine | `add_request(prompt: str\|list[int], sampling_params: SamplingParams): void` | 添加请求到调度队列 |
| LLMEngine | `step(): tuple` | 执行一次调度+推理+后处理 | [llm_engine.py](nanovllm%2Fengine%2Fnanovllm%2Fengine%2Fllm_engine.py&isFile=true) |
| LLMEngine | `is_finished(): bool` | 判断是否所有请求完成 | [llm_engine.py](nanovllm%2Fengine%2Fnanovllm%2Fengine%2Fllm_engine.py&isFile=true) |
| LLMEngine | `generate(prompts: list, sampling_params: SamplingParams\|list, use_tqdm: bool): list[dict]` | 批量生成主入口 |
| ModelRunner | `__init__(config: Config, rank: int, event: Event): void` | 初始化分布式、模型、KV Cache、CUDA Graph | [model_runner.py](nanovllm%2Fengine%2Fnanovllm%2Fengine%2Fmodel_runner.py&isFile=true) |
| ModelRunner | `exit(): void` | 清理共享内存、CUDA Graph、进程组 | [model_runner.py](nanovllm%2Fengine%2Fnanovllm%2Fengine%2Fmodel_runner.py&isFile=true) |
| ModelRunner | `loop(): void` | 非 0 号 rank 的 RPC 循环 | [model_runner.py](nanovllm%2Fengine%2Fnanovllm%2Fengine%2Fmodel_runner.py&isFile=true) |
| ModelRunner | `read_shm(): tuple` | 从共享内存读取方法名与参数 | [model_runner.py](nanovllm%2Fengine%2Fnanovllm%2Fengine%2Fmodel_runner.py&isFile=true) |
| ModelRunner | `write_shm(method_name: str, *args): void` | 向共享内存写入方法名与参数 | [model_runner.py](nanovllm%2Fengine%2Fnanovllm%2Fengine%2Fmodel_runner.py&isFile=true) |
| ModelRunner | `call(method_name: str, *args): any` | 统一 RPC 调用入口 | [model_runner.py](nanovllm%2Fengine%2Fnanovllm%2Fengine%2Fmodel_runner.py&isFile=true) |
| ModelRunner | `warmup_model(): void` | 预热模型、触发显存分配 | [model_runner.py](nanovllm%2Fengine%2Fnanovllm%2Fengine%2Fmodel_runner.py&isFile=true) |
| ModelRunner | `allocate_kv_cache(): void` | 按剩余显存分配 KV Cache | [model_runner.py](nanovllm%2Fengine%2Fnanovllm%2Fengine%2Fmodel_runner.py&isFile=true) |
| ModelRunner | `prepare_block_tables(seqs: list[Sequence]): Tensor` | 构造 padded block_tables | [model_runner.py](nanovllm%2Fengine%2Fnanovllm%2Fengine%2Fmodel_runner.py&isFile=true) |
| ModelRunner | `prepare_prefill(seqs: list[Sequence]): tuple` | 构造 Prefill 输入与上下文 | [model_runner.py](nanovllm%2Fengine%2Fnanovllm%2Fengine%2Fmodel_runner.py&isFile=true) |
| ModelRunner | `prepare_decode(seqs: list[Sequence]): tuple` | 构造 Decode 输入与上下文 | [model_runner.py](nanovllm%2Fengine%2Fnanovllm%2Fengine%2Fmodel_runner.py&isFile=true) |
| ModelRunner | `prepare_sample(seqs: list[Sequence]): Tensor` | 构造采样温度张量 | [model_runner.py](nanovllm%2Fengine%2Fnanovllm%2Fengine%2Fmodel_runner.py&isFile=true) |
| ModelRunner | `run_model(input_ids: Tensor, positions: Tensor, is_prefill: bool): Tensor` | 执行前向（含 CUDA Graph 回放） | [model_runner.py](nanovllm%2Fengine%2Fnanovllm%2Fengine%2Fmodel_runner.py&isFile=true) |
| ModelRunner | `run(seqs: list[Sequence], is_prefill: bool): list[int]` | 完整推理步骤 | [model_runner.py](nanovllm%2Fengine%2Fnanovllm%2Fengine%2Fmodel_runner.py&isFile=true) |
| ModelRunner | `capture_cudagraph(): void` | 捕获 Decode 阶段的 CUDA Graph | [model_runner.py](nanovllm%2Fengine%2Fnanovllm%2Fengine%2Fmodel_runner.py&isFile=true) |
| Scheduler | `__init__(config: Config): void` | 初始化调度器与 BlockManager | [scheduler.py](nanovllm%2Fengine%2Fnanovllm%2Fengine%2Fscheduler.py&isFile=true) |
| Scheduler | `is_finished(): bool` | 判断队列是否为空 | [scheduler.py](nanovllm%2Fengine%2Fnanovllm%2Fengine%2Fscheduler.py&isFile=true) |
| Scheduler | `add(seq: Sequence): void` | 加入 waiting 队列 | [scheduler.py](nanovllm%2Fengine%2Fnanovllm%2Fengine%2Fscheduler.py&isFile=true) |
| Scheduler | `schedule(): tuple[list[Sequence], bool]` | 执行一次调度决策 | [scheduler.py](nanovllm%2Fengine%2Fnanovllm%2Fengine%2Fscheduler.py&isFile=true) |
| Scheduler | `preempt(seq: Sequence): void` | 抢占并回收 KV Cache | [scheduler.py](nanovllm%2Fengine%2Fnanovllm%2Fengine%2Fscheduler.py&isFile=true) |
| Scheduler | `postprocess(seqs: list[Sequence], token_ids: list[int], is_prefill: bool): void` | 更新序列状态、哈希块、判断结束 | [scheduler.py](nanovllm%2Fengine%2Fnanovllm%2Fengine%2Fscheduler.py&isFile=true) |
| BlockManager | `__init__(num_blocks: int, block_size: int): void` | 初始化块池 | [block_manager.py](nanovllm%2Fengine%2Fnanovllm%2Fengine%2Fblock_manager.py&isFile=true) |
| BlockManager | `compute_hash(token_ids: list[int], prefix: int): int` | 计算前缀哈希 | [block_manager.py](nanovllm%2Fengine%2Fnanovllm%2Fengine%2Fblock_manager.py&isFile=true) |
| BlockManager | `can_allocate(seq: Sequence): int` | 检查是否可分配，返回可复用块数 | [block_manager.py](nanovllm%2Fengine%2Fnanovllm%2Fengine%2Fblock_manager.py&isFile=true) |
| BlockManager | `allocate(seq: Sequence, num_cached_blocks: int): void` | 执行分配 | [block_manager.py](nanovllm%2Fengine%2Fnanovllm%2Fengine%2Fblock_manager.py&isFile=true) |
| BlockManager | `deallocate(seq: Sequence): void` | 释放序列占用的块 | [block_manager.py](nanovllm%2Fengine%2Fnanovllm%2Fengine%2Fblock_manager.py&isFile=true) |
| BlockManager | `can_append(seq: Sequence): bool` | 检查是否可追加新块 | [block_manager.py](nanovllm%2Fengine%2Fnanovllm%2Fengine%2Fblock_manager.py&isFile=true) |
| BlockManager | `may_append(seq: Sequence): void` | 按需追加新块 | [block_manager.py](nanovllm%2Fengine%2Fnanovllm%2Fengine%2Fblock_manager.py&isFile=true) |
| BlockManager | `hash_blocks(seq: Sequence): void` | 对已填充块计算哈希并注册 | [block_manager.py](nanovllm%2Fengine%2Fnanovllm%2Fengine%2Fblock_manager.py&isFile=true) |
| Sequence | `__init__(token_ids: list[int], sampling_params: SamplingParams): void` | 构造序列 | [sequence.py](nanovllm%2Fengine%2Fnanovllm%2Fengine%2Fsequence.py&isFile=true) |
| Sequence | `__len__(): int` | 返回 token 总数 | [sequence.py](nanovllm%2Fengine%2Fnanovllm%2Fengine%2Fsequence.py&isFile=true) |
| Sequence | `__getitem__(key: int): int` | 索引访问 token | [sequence.py](nanovllm%2Fengine%2Fnanovllm%2Fengine%2Fsequence.py&isFile=true) |
| Sequence | `is_finished(): bool` | 是否已完成 | [sequence.py](nanovllm%2Fengine%2Fnanovllm%2Fengine%2Fsequence.py&isFile=true) |
| Sequence | `num_completion_tokens(): int` | 已生成 token 数 | [sequence.py](nanovllm%2Fengine%2Fnanovllm%2Fengine%2Fsequence.py&isFile=true) |
| Sequence | `prompt_token_ids(): list[int]` | 获取 prompt token | [sequence.py](nanovllm%2Fengine%2Fnanovllm%2Fengine%2Fsequence.py&isFile=true) |
| Sequence | `completion_token_ids(): list[int]` | 获取生成 token | [sequence.py](nanovllm%2Fengine%2Fnanovllm%2Fengine%2Fsequence.py&isFile=true) |
| Sequence | `num_blocks(): int` | 所需块数 | [sequence.py](nanovllm%2Fengine%2Fnanovllm%2Fengine%2Fsequence.py&isFile=true) |
| Sequence | `last_block_num_tokens(): int` | 最后一块的 token 数 | [sequence.py](nanovllm%2Fengine%2Fnanovllm%2Fengine%2Fsequence.py&isFile=true) |
| Sequence | `block(i: int): list[int]` | 获取第 i 块 token | [sequence.py](nanovllm%2Fengine%2Fnanovllm%2Fengine%2Fsequence.py&isFile=true) |
| Sequence | `append_token(token_id: int): void` | 追加生成 token | [sequence.py](nanovllm%2Fengine%2Fnanovllm%2Fengine%2Fsequence.py&isFile=true) |
| Sequence | `__getstate__(): tuple` | 序列化（用于跨进程） | [sequence.py](nanovllm%2Fengine%2Fnanovllm%2Fengine%2Fsequence.py&isFile=true) |
| Sequence | `__setstate__(state: tuple): void` | 反序列化 | [sequence.py](nanovllm%2Fengine%2Fnanovllm%2Fengine%2Fsequence.py&isFile=true) |

#### 3.3.4.2 关键时序图 (Key Sequence Diagram)

以下时序图展示 `LLMEngine.generate` 从接收请求到返回结果的完整调用链：

```plantuml
@startuml
skinparam defaultFontName "Microsoft YaHei"
actor User
participant "LLMEngine" as Engine
participant "Scheduler" as Sched
participant "BlockManager" as BM
participant "ModelRunner" as MR
participant "Sequence" as Seq

User -> Engine : generate(prompts, sampling_params)
activate Engine
Engine -> Engine : add_request(prompt, sp)
Engine -> Seq : new Sequence(prompt, sp)
Engine -> Sched : add(seq)
Sched -> Sched : waiting.append(seq)

loop while not is_finished()
  Engine -> Engine : step()
  Engine -> Sched : schedule()
  activate Sched
  Sched -> BM : can_allocate(seq)
  BM --> Sched : num_cached_blocks
  Sched -> BM : allocate(seq, num_cached_blocks)
  Sched -> Sched : 设置 num_scheduled_tokens
  Sched --> Engine : (seqs, is_prefill=True)
  deactivate Sched

  Engine -> MR : call("run", seqs, is_prefill)
  activate MR
  MR -> MR : prepare_prefill(seqs)
  MR -> MR : set_context(...)
  MR -> MR : run_model(input_ids, positions, True)
  MR -> MR : sampler(logits, temperatures)
  MR -> MR : reset_context()
  MR --> Engine : token_ids
  deactivate MR

  Engine -> Sched : postprocess(seqs, token_ids, is_prefill)
  activate Sched
  Sched -> BM : hash_blocks(seq)
  Sched -> Seq : append_token(token_id)
  alt 达到 EOS 或 max_tokens
    Sched -> BM : deallocate(seq)
    Sched -> Sched : running.remove(seq)
  end
  deactivate Sched

  Engine -> Engine : 收集 outputs
end

Engine -> Engine : tokenizer.decode(token_ids)
Engine --> User : [{"text", "token_ids"}]
deactivate Engine
@enduml
```

**交互模式解读**：

- **同步阻塞**：`generate` 内部是同步循环，每次 `step()` 阻塞等待 GPU 完成。这是推理引擎的典型模式——批处理吞吐优先于单请求延迟。
- **职责划分**：`Scheduler` 只做"决策"（哪些序列、多少 token），`ModelRunner` 只做"执行"（张量准备、前向、采样），`BlockManager` 只做"资源管理"（块分配/回收）。三者通过 `Sequence` 对象共享状态，避免频繁数据拷贝。
- **性能考量**：`step()` 中通过 `perf_counter` 统计 Prefill/Decode 吞吐量（[llm_engine.py:L70-L76](nanovllm%2Fengine%2Fnanovllm%2Fengine%2Fllm_engine.py#L70-L76&isFile=true)），`num_tokens` 在 Prefill 时为正、Decode 时为负，用于区分两种阶段的吞吐统计。
- **张量并行**：`ModelRunner.call` 在 `world_size > 1` 时通过 `write_shm` 广播方法名与参数（[model_runner.py:L80-L84](nanovllm%2Fengine%2Fnanovllm%2Fengine%2Fmodel_runner.py#L80-L84&isFile=true)），非 0 号 rank 在 `loop()` 中阻塞等待（[model_runner.py:L57-L62](nanovllm%2Fengine%2Fnanovllm%2Fengine%2Fmodel_runner.py#L80-L84&isFile=true)），实现主从式 RPC。

#### 3.3.4.3 核心逻辑流程图/活动图 (Core Logic Flowchart/Activity Diagram)

以下活动图展示 `Scheduler.schedule` 的完整决策逻辑，这是模块中最复杂的调度算法：

```plantuml
@startuml
skinparam defaultFontName "Microsoft YaHei"
start
:scheduled_seqs = []\nnum_batched_tokens = 0;

while (waiting 非空 且 len(scheduled_seqs) < max_num_seqs?) is (是)
  :seq = waiting[0];
  :remaining = max_num_batched_tokens - num_batched_tokens;
  if (remaining == 0?) then (是)
    break
  endif
  if (seq.block_table 为空?) then (是)
    :num_cached_blocks = can_allocate(seq);
    if (num_cached_blocks == -1?) then (是)
      break
    endif
    :num_tokens = seq.num_tokens - num_cached_blocks * block_size;
  else (否)
    :num_tokens = seq.num_tokens - seq.num_cached_tokens;
  endif
  if (remaining < num_tokens 且 scheduled_seqs 非空?) then (是)
    break
  endif
  if (seq.block_table 为空?) then (是)
    :allocate(seq, num_cached_blocks);
  endif
  :seq.num_scheduled_tokens = min(num_tokens, remaining);
  :num_batched_tokens += seq.num_scheduled_tokens;
  if (seq 全部 token 已调度?) then (是)
    :seq.status = RUNNING;
    :waiting.popleft();
    :running.append(seq);
  endif
  :scheduled_seqs.append(seq);
endwhile

if (scheduled_seqs 非空?) then (是)
  :return (scheduled_seqs, True);
  stop
endif

while (running 非空 且 len(scheduled_seqs) < max_num_seqs?) is (是)
  :seq = running.popleft();
  while (not can_append(seq)?) is (是)
    if (running 非空?) then (是)
      :preempt(running.pop());
    else (否)
      :preempt(seq);
      break
    endif
  endwhile
  :seq.num_scheduled_tokens = 1;
  :seq.is_prefill = False;
  :may_append(seq);
  :scheduled_seqs.append(seq);
endwhile

:running.extendleft(reversed(scheduled_seqs));
:return (scheduled_seqs, False);
stop
@enduml
```

**流程图解读**：

- **两阶段调度**：先尝试 Prefill（`waiting` 队列），若成功则直接返回；否则进入 Decode（`running` 队列）。这保证了新请求优先获得资源，避免长尾延迟。
- **Chunked Prefill 限制**：`remaining < num_tokens and scheduled_seqs` 条件（[scheduler.py:L40-L41](nanovllm%2Fengine%2Fnanovllm%2Fengine%2Fscheduler.py#L40-L41&isFile=true)）确保只有"首个序列"允许被分块，避免多序列同时分块导致调度碎片化。
- **抢占机制**：Decode 阶段若 `can_append` 失败，会从 `running` 尾部弹出序列进行 `preempt`（[scheduler.py:L53-L60](nanovllm%2Fengine%2Fnanovllm%2Fengine%2Fscheduler.py#L53-L60&isFile=true)），将其状态回退为 `WAITING` 并释放 KV Cache。这是"以时间换空间"的经典策略。
- **健壮性**：`assert scheduled_seqs`（[scheduler.py:L61](nanovllm%2Fengine%2Fnanovllm%2Fengine%2Fscheduler.py#L61&isFile=true)）保证 Decode 阶段至少调度一个序列，否则说明 `running` 非空但无法调度，属于逻辑错误。
- **效率**：`running.extendleft(reversed(scheduled_seqs))`（[scheduler.py:L62](nanovllm%2Fengine%2Fnanovllm%2Fengine%2Fscheduler.py#L62&isFile=true)）将已调度序列按原顺序放回队首，避免顺序错乱。

#### 3.3.4.4 实体关系图 (ER Diagram)

根据代码分析，该模块**不涉及持久化实体**（无数据库、无 ORM 模型、无文件持久化）。`Sequence`、`Block`、`Config` 等均为内存对象，生命周期与进程一致。故无 ER 图。


### 3.3.5 功能与用例分析

- **批量文本生成**
  - **功能描述**：接收一组 prompt（字符串或 token id 列表），返回对应的生成文本与 token id。
  - **典型用例**：用户调用 `llm.generate(["introduce yourself"], SamplingParams(temperature=0.6))`，期望得到模型生成的自我介绍。
- **实现入口**：[LLMEngine.generate](nanovllm%2Fengine%2Fnanovllm%2Fengine%2Fllm_engine.py#L58-L80&isFile=true)

- **前缀缓存复用**
  - **功能描述**：当多个请求共享相同前缀时，复用已计算的 KV Cache，避免重复计算。
  - **典型用例**：多轮对话中，system prompt 相同，第二个请求可复用第一个请求的 system prompt KV Cache。
- **实现入口**：[BlockManager.can_allocate](nanovllm%2Fengine%2Fnanovllm%2Fengine%2Fblock_manager.py#L58-L74&isFile=true)、[BlockManager.hash_blocks](nanovllm%2Fengine%2Fnanovllm%2Fengine%2Fblock_manager.py#L58-L74&isFile=true)

- **Chunked Prefill**
  - **功能描述**：当 prompt 过长超过 `max_num_batched_tokens` 时，分多次 Prefill 完成。
  - **典型用例**：输入 8192 token 的 prompt，`max_num_batched_tokens=16384`，可一次完成；若输入 20000 token，则分两次。
- **实现入口**：[Scheduler.schedule](nanovllm%2Fengine%2Fnanovllm%2Fengine%2Fscheduler.py#L25-L62&isFile=true)

- **抢占式调度**
  - **功能描述**：当显存不足时，将部分运行中序列回退到 waiting 队列，释放 KV Cache 给新请求。
  - **典型用例**：高并发场景下，新请求到达但 KV Cache 已满，调度器抢占低优先级序列。
- **实现入口**：[Scheduler.preempt](nanovllm%2Fengine%2Fnanovllm%2Fengine%2Fscheduler.py#L64-L68&isFile=true)

- **张量并行推理**
  - **功能描述**：将模型切分到多张 GPU，通过 NCCL 通信实现并行前向。
  - **典型用例**：`tensor_parallel_size=2` 时，模型权重与 KV Cache 按 head 维度切分到 2 张卡。
- **实现入口**：[ModelRunner.__init__](nanovllm%2Fengine%2Fnanovllm%2Fengine%2Fmodel_runner.py#L16-L44&isFile=true)、[ModelRunner.call](nanovllm%2Fengine%2Fnanovllm%2Fengine%2Fmodel_runner.py#L16-L44&isFile=true)

- **CUDA Graph 加速**
  - **功能描述**：将 Decode 阶段的计算图捕获为 CUDA Graph，避免 kernel launch 开销。
  - **典型用例**：`enforce_eager=False` 时，Decode 阶段使用 CUDA Graph 回放，显著降低小 batch 延迟。
- **实现入口**：[ModelRunner.capture_cudagraph](nanovllm%2Fengine%2Fnanovllm%2Fengine%2Fmodel_runner.py#L209-L217&isFile=true)、[ModelRunner.run_model](nanovllm%2Fengine%2Fnanovllm%2Fengine%2Fmodel_runner.py#L209-L217&isFile=true)

- **动态 KV Cache 分配**
  - **功能描述**：根据 GPU 剩余显存动态计算可分配的 KV Cache 块数。
  - **典型用例**：`gpu_memory_utilization=0.9` 时，引擎自动计算可容纳的块数，避免 OOM。
- **实现入口**：[ModelRunner.allocate_kv_cache](nanovllm%2Fengine%2Fnanovllm%2Fengine%2Fmodel_runner.py#L98-L115&isFile=true)


### 3.3.6 接口设计

#### 3.3.6.1 对外接口 (Public APIs)

**接口名称：`LLM` 类**

| 项目 | 内容 |
|------|------|
| 文件位置 | [llm.py:L4-L5](nanovllm%2Fengine%2Fnanovllm%2Fllm.py#L4-L5&isFile=true) |
| 功能概述 | 对外暴露的推理引擎入口，继承自 `LLMEngine`，用户通过 `LLM(path, **kwargs)` 创建实例 |
| 参数列表 | `model: str`（必需）— 模型本地路径；`**kwargs`（可选）— 透传给 `Config` 的参数，如 `enforce_eager`、`tensor_parallel_size`、`max_model_len` 等 |
| 返回值 | `LLM` 实例 |
| 异常处理 | `Config.__post_init__` 中断言模型路径存在、`kvcache_block_size % 256 == 0`、`1 <= tensor_parallel_size <= 8`，失败抛 `AssertionError` |

**接口名称：`LLMEngine.generate()`**

| 项目 | 内容 |
|------|------|
| 文件位置 | [llm_engine.py:L58-L80](nanovllm%2Fengine%2Fnanovllm%2Fengine%2Fllm_engine.py#L58-L80&isFile=true) |
| 功能概述 | 批量生成主入口，接收 prompt 列表与采样参数，返回生成结果 |
| 参数列表 | `prompts: list[str] \|
| 返回值 | `list[dict]`，每个元素为 `{"text": str, "token_ids": list[int]}`，按 `seq_id` 排序 |
| 异常处理 | 若 `sampling_params` 为单个对象，会广播到所有 prompt；若 prompt 为字符串，内部调用 `tokenizer.encode` |

**接口名称：`LLMEngine.add_request()`**

| 项目 | 内容 |
|------|------|
| 文件位置 | [llm_engine.py:L41-L45](nanovllm%2Fengine%2Fnanovllm%2Fengine%2Fllm_engine.py#L41-L45&isFile=true) |
| 功能概述 | 添加单个请求到调度队列，支持流式调用 |
| 参数列表 | `prompt: str \|
| 返回值 | `None` |
| 异常处理 | 无显式异常，依赖 `Sequence` 构造 |

**接口名称：`LLMEngine.step()`**

| 项目 | 内容 |
|------|------|
| 文件位置 | [llm_engine.py:L47-L53](nanovllm%2Fengine%2Fnanovllm%2Fengine%2Fllm_engine.py#L47-L53&isFile=true) |
| 功能概述 | 执行一次调度+推理+后处理，返回已完成序列的输出 |
| 参数列表 | 无 |
| 返回值 | `tuple[list[tuple[int, list[int]]], int]` — 已完成序列的 `(seq_id, completion_token_ids)` 列表，以及本次调度的 token 数（Prefill 为正，Decode 为负） |
| 异常处理 | 若 `scheduler.schedule` 返回空序列，会触发 `assert scheduled_seqs` |

**接口名称：`SamplingParams`**

| 项目 | 内容 |
|------|------|
| 文件位置 | [sampling_params.py:L5-L12](nanovllm%2Fengine%2Fnanovllm%2Fsampling_params.py#L5-L12&isFile=true) |
| 功能概述 | 采样参数数据类 |
| 参数列表 | `temperature: float = 1.0`；`max_tokens: int = 64`；`ignore_eos: bool = False` |
| 返回值 | `SamplingParams` 实例 |
| 异常处理 | `__post_init__` 断言 `temperature > 1e-10`，禁止贪心采样 |

**接口名称：`Config`**

| 项目 | 内容 |
|------|------|
| 文件位置 | [config.py:L7-L24](nanovllm%2Fengine%2Fnanovllm%2Fconfig.py#L7-L24&isFile=true) |
| 功能概述 | 全局配置数据类，自动从 HuggingFace 配置读取 `max_position_embeddings` |
| 参数列表 | `model: str`（必需）；`max_num_batched_tokens: int = 16384`；`max_num_seqs: int = 512`；`max_model_len: int = 4096`；`gpu_memory_utilization: float = 0.9`；`tensor_parallel_size: int = 1`；`enforce_eager: bool = False`；`kvcache_block_size: int = 256`；`num_kvcache_blocks: int = -1` |
| 返回值 | `Config` 实例 |
| 异常处理 | 断言模型路径存在、块大小整除 256、TP 大小在 [1,8] 范围内 |

#### 3.3.6.2 内部关键交互 (Key Internal Interactions)

1. **`LLMEngine` ↔ `Scheduler`**：`LLMEngine.step()` 调用 `Scheduler.schedule()` 获取待执行序列，再调用 `Scheduler.postprocess()` 更新状态。这是引擎的"决策-执行-反馈"闭环核心。

2. **`Scheduler` ↔ `BlockManager`**：调度器在 Prefill 阶段调用 `can_allocate`/`allocate`，在 Decode 阶段调用 `can_append`/`may_append`，在序列完成时调用 `deallocate`。`BlockManager` 是调度器的"资源账本"。

3. **`LLMEngine` ↔ `ModelRunner`**：通过 `ModelRunner.call("run", seqs, is_prefill)` 触发推理。`call` 方法在 TP>1 时通过共享内存广播，实现主从 RPC。

4. **`ModelRunner` ↔ `Context`**：`prepare_prefill`/`prepare_decode` 调用 `set_context` 写入全局上下文，模型层通过 `get_context` 读取。这是"数据准备"与"模型计算"之间的解耦点。

5. **`ModelRunner` ↔ `Sequence`**：`prepare_prefill` 读取 `seq.num_cached_tokens`、`seq.block_table` 等字段构造张量；`run` 返回的 token_ids 由 `Scheduler.postprocess` 写回 `Sequence`。


### 3.3.7 核心实现与设计模式

#### 3.3.7.1 核心算法/逻辑详解

##### 3.3.7.1.1 前缀哈希缓存算法

`BlockManager.compute_hash` 使用 xxhash 计算块级前缀哈希（[block_manager.py:L34-L40](nanovllm%2Fengine%2Fnanovllm%2Fengine%2Fblock_manager.py#L34-L40&isFile=true)）：

```python
@classmethod
def compute_hash(cls, token_ids: list[int], prefix: int = -1):
    h = xxhash.xxh64()
    if prefix != -1:
        h.update(prefix.to_bytes(8, "little"))
    h.update(np.array(token_ids).tobytes())
    return h.intdigest()
```

**算法要点**：
- **链式哈希**：`prefix` 参数将前一块的哈希值作为本块的"前缀"，形成链式依赖。这样即使两个请求的某一块 token 相同，若前缀不同，哈希也不同——保证语义正确性。
- **复杂度**：单块哈希 O(block_size)，全序列哈希 O(num_tokens)。
- **碰撞处理**：`can_allocate` 中额外校验 `self.blocks[block_id].token_ids != token_ids`（[block_manager.py:L65](nanovllm%2Fengine%2Fnanovllm%2Fengine%2Fblock_manager.py#L65&isFile=true)），防止哈希碰撞导致错误复用。

##### 3.3.7.1.2 KV Cache 显存分配算法

`ModelRunner.allocate_kv_cache` 根据剩余显存动态计算块数（[model_runner.py:L98-L115](nanovllm%2Fengine%2Fnanovllm%2Fengine%2Fmodel_runner.py#L98-L115&isFile=true)）：

```python
free, total = torch.cuda.mem_get_info()
used = total - free
peak = torch.cuda.memory_stats()["allocated_bytes.all.peak"]
current = torch.cuda.memory_stats()["allocated_bytes.all.current"]
num_kv_heads = hf_config.num_key_value_heads // self.world_size
head_dim = getattr(hf_config, "head_dim", hf_config.hidden_size // hf_config.num_attention_heads)
block_bytes = 2 * hf_config.num_hidden_layers * self.block_size * num_kv_heads * head_dim * hf_config.dtype.itemsize
config.num_kvcache_blocks = int(total * config.gpu_memory_utilization - used - peak + current) // block_bytes
```

**算法要点**：
- **显存预算**：`total * gpu_memory_utilization - used - peak + current` 计算可用于 KV Cache 的显存。`peak - current` 修正了 PyTorch 缓存分配器的"已释放但未归还"部分。
- **块字节数**：`2 * num_layers * block_size * num_kv_heads * head_dim * dtype_size`，其中 `2` 表示 K 和 V。
- **张量并行切分**：`num_kv_heads // world_size` 将 KV head 切分到各卡。
- **布局**：`torch.empty(2, num_layers, num_blocks, block_size, num_kv_heads, head_dim)`，第 0 维区分 K/V，便于按层切片赋值给各 Attention 模块。

##### 3.3.7.1.3 CUDA Graph 捕获算法

`ModelRunner.capture_cudagraph` 为 Decode 阶段捕获多 batch size 的 CUDA Graph（[model_runner.py:L209-L217](nanovllm%2Fengine%2Fnanovllm%2Fengine%2Fmodel_runner.py#L209-L217&isFile=true)）：

```python
self.graph_bs = [1, 2, 4, 8] + list(range(16, max_bs + 1, 16))
for bs in reversed(self.graph_bs):
    graph = torch.cuda.CUDAGraph()
    set_context(False, slot_mapping=slot_mapping[:bs], context_lens=context_lens[:bs], block_tables=block_tables[:bs])
    outputs[:bs] = self.model(input_ids[:bs], positions[:bs])    # warmup
    with torch.cuda.graph(graph, self.graph_pool):
        outputs[:bs] = self.model(input_ids[:bs], positions[:bs])    # capture
    if self.graph_pool is None:
        self.graph_pool = graph.pool()
    self.graphs[bs] = graph
```

**算法要点**：
- **batch size 阶梯**：`[1, 2, 4, 8, 16, 32, ..., max_bs]`，覆盖常见 batch 大小，运行时通过 `next(x for x in self.graph_bs if x >= bs)` 选择最小可容纳的图（[model_runner.py:L192](nanovllm%2Fengine%2Fnanovllm%2Fengine%2Fmodel_runner.py#L192&isFile=true)）。
- **共享内存池**：`self.graph_pool` 让所有图共享显存池，减少总显存占用。
- **倒序捕获**：`reversed(self.graph_bs)` 从大到小捕获，确保大图先分配显存池，小图复用。
- **回放**：`run_model` 中通过 `graph.replay()` 执行（[model_runner.py:L198](nanovllm%2Fengine%2Fnanovllm%2Fengine%2Fmodel_runner.py#L198&isFile=true)），避免 kernel launch 开销。

#### 3.3.7.2 设计模式应用分析

- **模板方法模式（Template Method）**：`LLMEngine.generate` 定义了"添加请求 → 循环 step → 收集输出 → 解码"的骨架（[llm_engine.py:L58-L80](nanovllm%2Fengine%2Fnanovllm%2Fengine%2Fllm_engine.py#L58-L80&isFile=true)），具体 `step` 逻辑由子类或内部方法实现。优点：流程统一；缺点：`generate` 与 `step` 耦合较紧，扩展性受限。

- **策略模式（Strategy）**：`Scheduler.schedule` 中 Prefill 与 Decode 是两种不同的调度策略，通过 `is_prefill` 标志切换（[scheduler.py:L25-L62](nanovllm%2Fengine%2Fnanovllm%2Fengine%2Fscheduler.py#L25-L62&isFile=true)）。优点：逻辑清晰；缺点：未抽象为独立策略类，扩展新策略需修改 `schedule`。

- **单例模式（Singleton）**：`context.py` 中的 `_CONTEXT` 是全局单例（[context.py:L15-L26](nanovllm%2Fengine%2Fnanovllm%2Futils%2Fcontext.py#L15-L26&isFile=true)），通过 `set_context`/`get_context`/`reset_context` 访问。优点：避免层层传参；缺点：全局状态不利于测试与并发（但推理引擎是单线程主循环，可接受）。

- **对象池模式（Object Pool）**：`BlockManager` 维护 `free_block_ids` 与 `used_block_ids`（[block_manager.py:L27-L32](nanovllm%2Fengine%2Fnanovllm%2Fengine%2Fblock_manager.py#L27-L32&isFile=true)），实现块的复用。优点：减少分配开销；缺点：需谨慎处理引用计数。

- **代理模式（Proxy）**：`ModelRunner.call` 在 TP>1 时通过共享内存代理远程 rank 的方法调用（[model_runner.py:L80-L84](nanovllm%2Fengine%2Fnanovllm%2Fengine%2Fmodel_runner.py#L80-L84&isFile=true)）。优点：调用方无感知；缺点：序列化开销。

- **空对象模式（Null Object）**：`LLM` 类为空子类（[llm.py:L4-L5](nanovllm%2Fengine%2Fnanovllm%2Fllm.py#L4-L5&isFile=true)），提供品牌名而不增加逻辑。优点：语义清晰；缺点：增加一层间接。


### 3.3.8 关键数据结构与模型

#### 3.3.8.1 `Sequence`

- **定义位置**：[sequence.py:L13-L88](nanovllm%2Fengine%2Fnanovllm%2Fengine%2Fsequence.py#L13-L88&isFile=true)
- **字段说明**：
  - `seq_id: int` — 全局自增 ID（`Sequence.counter`）
  - `status: SequenceStatus` — 状态枚举（WAITING/RUNNING/FINISHED）
  - `token_ids: list[int]` — 完整 token 序列（prompt + 生成）
  - `last_token: int` — 最后一个 token（Decode 输入）
  - `num_tokens: int` — 当前总 token 数
  - `num_prompt_tokens: int` — prompt token 数
  - `num_cached_tokens: int` — 已写入 KV Cache 的 token 数
  - `num_scheduled_tokens: int` — 本次调度分配的 token 数
  - `is_prefill: bool` — 是否处于 Prefill 阶段
  - `block_table: list[int]` — KV Cache 块 ID 列表
  - `temperature/max_tokens/ignore_eos` — 采样参数快照
- **核心作用**：贯穿调度、执行、后处理全流程的"请求载体"。
- **数据流转**：`LLMEngine.add_request` 创建 → `Scheduler.add` 入队 → `Scheduler.schedule` 修改 `num_scheduled_tokens`/`block_table` → `ModelRunner.prepare_*` 读取 → `Scheduler.postprocess` 调用 `append_token` → 完成后 `deallocate` 并移除。

#### 3.3.8.2 `Block`

- **定义位置**：[block_manager.py:L8-L22](nanovllm%2Fengine%2Fnanovllm%2Fengine%2Fblock_manager.py#L8-L22&isFile=true)
- **字段说明**：
  - `block_id: int` — 块 ID
  - `ref_count: int` — 引用计数（多序列共享时 > 1）
  - `hash: int` — 前缀哈希（-1 表示未计算）
  - `token_ids: list[int]` — 块内 token（用于哈希碰撞校验）
- **核心作用**：KV Cache 的最小分配单元，支持跨序列共享。
- **数据流转**：`BlockManager.__init__` 创建 → `_allocate_block` 重置 → `hash_blocks` 更新哈希 → `deallocate` 递减引用计数 → 归零后回收到 `free_block_ids`。

#### 3.3.8.3 `Context`

- **定义位置**：[context.py:L5-L13](nanovllm%2Fengine%2Fnanovllm%2Futils%2Fcontext.py#L5-L13&isFile=true)
- **字段说明**：
  - `is_prefill: bool` — 阶段标志
  - `cu_seqlens_q/k: Tensor` — 累积序列长度（用于 FlashAttention varlen）
  - `max_seqlen_q/k: int` — 最大序列长度
  - `slot_mapping: Tensor` — token 到 KV Cache 槽位的映射
  - `context_lens: Tensor` — Decode 阶段上下文长度
  - `block_tables: Tensor` — PagedAttention 块表
- **核心作用**：模型层与运行时之间的"数据契约"，避免显式传参。
- **数据流转**：`prepare_prefill`/`prepare_decode` 调用 `set_context` 写入 → 模型层 `get_context` 读取 → `run` 末尾 `reset_context` 清空。

#### 3.3.8.4 `Config`

- **定义位置**：[config.py:L7-L24](nanovllm%2Fengine%2Fnanovllm%2Fconfig.py#L7-L24&isFile=true)
- **字段说明**：见 6.1 节。
- **核心作用**：全局配置中心，`num_kvcache_blocks` 在 `allocate_kv_cache` 中被动态填充。
- **数据流转**：`LLMEngine.__init__` 创建 → 传递给 `Scheduler`/`ModelRunner` → `ModelRunner.allocate_kv_cache` 修改 `num_kvcache_blocks` → `Scheduler` 读取。

#### 3.3.8.5 `SamplingParams`

- **定义位置**：[sampling_params.py:L5-L12](nanovllm%2Fengine%2Fnanovllm%2Fsampling_params.py#L5-L12&isFile=true)
- **字段说明**：`temperature`、`max_tokens`、`ignore_eos`。
- **核心作用**：采样控制参数，被 `Sequence` 快照。
- **数据流转**：用户创建 → `Sequence.__init__` 读取 → `Scheduler.postprocess` 读取 `max_tokens`/`ignore_eos` 判断结束。


### 3.3.9 错误处理与健壮性

#### 3.3.9.1 错误处理策略

- **断言（Assertion）为主**：代码中大量使用 `assert` 进行前置条件校验，如 `Config.__post_init__` 校验路径与参数（[config.py:L19-L24](nanovllm%2Fengine%2Fnanovllm%2Fconfig.py#L19-L24&isFile=true)）、`SamplingParams.__post_init__` 禁止贪心（[sampling_params.py:L10-L12](nanovllm%2Fengine%2Fnanovllm%2Fconfig.py#L19-L24&isFile=true)）、`BlockManager._allocate_block` 校验引用计数（[block_manager.py:L45](nanovllm%2Fengine%2Fnanovllm%2Fconfig.py#L19-L24&isFile=true)）、`Scheduler.schedule` 保证至少调度一个序列（[scheduler.py:L61](nanovllm%2Fengine%2Fnanovllm%2Fconfig.py#L19-L24&isFile=true)）。
- **无显式异常类**：模块未定义自定义异常，依赖 Python 内置 `AssertionError`、`RuntimeError` 等。这在研究型项目中常见，但生产环境建议替换为显式异常。
- **失败快速（Fail-Fast）**：`can_allocate` 返回 `-1` 表示无法分配（[block_manager.py:L73-L74](nanovllm%2Fengine%2Fnanovllm%2Fengine%2Fblock_manager.py#L73-L74&isFile=true)），`schedule` 立即 `break`，避免部分分配导致状态不一致。

#### 3.3.9.2 日志记录 (Logging)

根据代码分析，**模块未使用 `logging` 模块**。唯一的"日志"是 `LLMEngine.generate` 中的 tqdm 进度条（[llm_engine.py:L64-L77](nanovllm%2Fengine%2Fnanovllm%2Fengine%2Fllm_engine.py#L64-L77&isFile=true)），显示 Prefill/Decode 吞吐量。这导致：
- 优点：无日志开销，性能优先。
- 缺点：生产环境难以排查问题，建议增加 `logging` 记录关键事件（如抢占、OOM、CUDA Graph 捕获失败）。

#### 3.3.9.3 边界条件与校验 (Boundary Conditions & Validation)

- **模型路径校验**：`assert os.path.isdir(self.model)`（[config.py:L20](nanovllm%2Fengine%2Fnanovllm%2Fconfig.py#L20&isFile=true)）。
- **块大小校验**：`assert self.kvcache_block_size % 256 == 0`（[config.py:L21](nanovllm%2Fengine%2Fnanovllm%2Fconfig.py#L21&isFile=true)），确保与 FlashAttention 对齐。
- **TP 大小校验**：`assert 1 <= self.tensor_parallel_size <= 8`（[config.py:L22](nanovllm%2Fengine%2Fnanovllm%2Fconfig.py#L22&isFile=true)）。
- **max_model_len 裁剪**：`min(self.max_model_len, self.hf_config.max_position_embeddings)`（[config.py:L24](nanovllm%2Fengine%2Fnanovllm%2Fconfig.py#L24&isFile=true)），防止超出模型位置编码范围。
- **KV Cache 块数校验**：`assert config.num_kvcache_blocks > 0`（[model_runner.py:L108](nanovllm%2Fengine%2Fnanovllm%2Fengine%2Fmodel_runner.py#L108&isFile=true)），防止显存不足时静默失败。
- **采样温度校验**：`assert self.temperature > 1e-10`（[sampling_params.py:L12](nanovllm%2Fengine%2Fnanovllm%2Fsampling_params.py#L12&isFile=true)），禁止贪心采样（可能因未实现 argmax 路径）。
- **块索引校验**：`assert 0 <= i < self.num_blocks`（[sequence.py:L65](nanovllm%2Fengine%2Fnanovllm%2Fengine%2Fsequence.py#L65&isFile=true)）。
- **序列化边界**：`Sequence.__getstate__` 在 Prefill 阶段序列化完整 `token_ids`，Decode 阶段仅序列化 `last_token`（[sequence.py:L73-L75](nanovllm%2Fengine%2Fnanovllm%2Fengine%2Fsequence.py#L73-L75&isFile=true)），减少跨进程传输开销。


### 3.3.10 依赖关系分析

#### 3.3.10.1 内部依赖

- **`engine/llm_engine.py`** 依赖 `config`、`sampling_params`、`engine/sequence`、`engine/scheduler`、`engine/model_runner`。
- **`engine/scheduler.py`** 依赖 `config`、`engine/sequence`、`engine/block_manager`。
- **`engine/model_runner.py`** 依赖 `config`、`engine/sequence`、`models/qwen3`、`layers/sampler`、`utils/context`、`utils/loader`。
- **`engine/block_manager.py`** 依赖 `engine/sequence`。
- **`engine/sequence.py`** 依赖 `sampling_params`。
- **`utils/context.py`** 仅依赖 `torch`。
- **`utils/loader.py`** 仅依赖 `torch`、`safetensors`。

**依赖方向**：`llm_engine` → `scheduler`/`model_runner` → `block_manager`/`sequence` → `sampling_params`/`config`。无循环依赖，层次清晰。

#### 3.3.10.2 外部依赖

**标准库**：
- `os`、`time`、`random`、`copy`、`enum`、`itertools`、`collections`、`dataclasses`、`atexit`、`pickle`、`glob`、`multiprocessing`（含 `synchronize.Event`、`shared_memory.SharedMemory`）。

**第三方框架/库**：
- **`torch`**：核心计算框架，用于张量、CUDA、分布式（`torch.distributed`）、CUDA Graph（`torch.cuda.CUDAGraph`）。影响：所有 GPU 操作依赖 PyTorch 版本兼容性。
- **`transformers`**：`AutoConfig`、`AutoTokenizer`，用于读取模型配置与分词。影响：模型路径必须是 HuggingFace 格式。
- **`xxhash`**：高性能哈希库，用于前缀哈希。影响：哈希碰撞概率极低，但需注意跨平台一致性。
- **`numpy`**：用于 `np.array(token_ids).tobytes()` 的快速序列化（[block_manager.py:L39](nanovllm%2Fengine%2Fnanovllm%2Fengine%2Fblock_manager.py#L39&isFile=true)）。
- **`safetensors`**：安全张量格式，用于权重加载（[loader.py:L5](nanovllm%2Fengine%2Fnanovllm%2Futils%2Floader.py#L5&isFile=true)）。
- **`tqdm`**：进度条显示（[llm_engine.py:L4](nanovllm%2Fengine%2Fnanovllm%2Fengine%2Fllm_engine.py#L4&isFile=true)）。

**公司内部其他模块**：
- **`nanovllm.models.qwen3`**：`Qwen3ForCausalLM` 模型定义（[model_runner.py:L9](nanovllm%2Fengine%2Fnanovllm%2Fengine%2Fmodel_runner.py#L9&isFile=true)）。
- **`nanovllm.layers.sampler`**：`Sampler` 采样器（[model_runner.py:L10](nanovllm%2Fengine%2Fnanovllm%2Fengine%2Fmodel_runner.py#L10&isFile=true)）。

**关键第三方库影响分析**：
- **PyTorch**：版本需支持 `torch.cuda.CUDAGraph`（≥1.10）、`torch.distributed` NCCL 后端、`pin_memory` 异步拷贝。版本不匹配会导致 CUDA Graph 捕获失败或分布式初始化异常。
- **transformers**：`AutoConfig.from_pretrained` 需能解析模型目录下的 `config.json`；`AutoTokenizer` 需支持 `use_fast=True`。
- **xxhash**：`xxh64` 的 `intdigest()` 返回 64 位整数，作为 `dict` 键高效。若替换为 Python 内置 `hash`，会因随机化种子导致跨进程不一致。


**文档结束**。本文档基于 `nanovllm/engine` 与 `nanovllm/utils` 目录下的全部源码，结合 `config.py`、`sampling_params.py`、`llm.py` 等根目录文件进行综合分析，共引用代码位置 50+ 处，覆盖类定义、方法实现、算法细节与设计模式。


## 3.4 模型与神经网络层 (Models & Layers) 模块实现设计文档

### 3.4.1 模块介绍

#### 3.4.1.1 模块用途

`模型与神经网络层`（Models & Layers）模块是 Nano-vLLM 推理引擎的核心计算模块，负责承载大语言模型（LLM）的**全部神经网络计算逻辑**。该模块以 Qwen3 模型为参考实现，构建了一套完整的、支持**张量并行（Tensor Parallelism, TP）**、**PagedAttention KV 缓存**、**FlashAttention 加速**以及**CUDA Graph 友好**的高性能推理网络层。

模块路径：`nanovllm/models`、`nanovllm/layers`

#### 3.4.1.2 系统定位

在 Nano-vLLM 整体架构中，本模块处于**计算核心层**，其上下游关系如下：

- **上游**：由 `nanovllm/engine`（调度器、模型运行器）驱动，接收 `input_ids`、`positions` 以及通过 `nanovllm/utils/context.py` 传递的全局上下文（`Context`）。
- **下游**：依赖 PyTorch、FlashAttention、Triton 等底层算子库完成实际张量计算。
- **横向**：与 `nanovllm/utils/context.py` 中的 `get_context()` 紧密耦合，通过全局上下文获取 `slot_mapping`、`block_tables`、`cu_seqlens_q` 等 PagedAttention 元数据。

#### 3.4.1.3 主要职责

1. **模型结构定义**：定义 Qwen3 的 Decoder-only Transformer 结构（Attention、MLP、DecoderLayer、Model、ForCausalLM）。
2. **张量并行切分**：通过 `ColumnParallelLinear`、`RowParallelLinear`、`QKVParallelLinear`、`VocabParallelEmbedding` 等实现权重在多卡上的切分与通信。
3. **KV 缓存管理**：通过 Triton kernel `store_kvcache_kernel` 将 K/V 写入 PagedAttention 缓存块。
4. **注意力计算**：封装 FlashAttention 的 prefill 与 decode 两种路径。
5. **算子融合与编译优化**：使用 `@torch.compile` 对 RMSNorm、RoPE、SiluAndMul、Sampler 进行图编译加速。
6. **采样**：实现基于 Gumbel-Max 技巧的随机采样。


### 3.4.2 功能描述

- **Qwen3 模型前向推理**：实现从 `input_ids` 到 `hidden_states` 再到 `logits` 的完整前向路径。关键代码：[qwen3.py:L185-L196](nanovllm%2Fmodels%2Fnanovllm%2Fmodels%2Fqwen3.py#L185-L196&isFile=true)（`Qwen3Model.forward`）、[qwen3.py:L220-L225](nanovllm%2Fmodels%2Fnanovllm%2Fmodels%2Fqwen3.py#L185-L196&isFile=true)（`Qwen3ForCausalLM.forward`）、[qwen3.py:L227-L232](nanovllm%2Fmodels%2Fnanovllm%2Fmodels%2Fqwen3.py#L185-L196&isFile=true)（`compute_logits`）。

- **多头/分组查询注意力（GQA）**：支持 `num_heads != num_kv_heads` 的 GQA 结构，并按 TP 切分。关键代码：[qwen3.py:L13-L96](nanovllm%2Fmodels%2Fnanovllm%2Fmodels%2Fqwen3.py#L13-L96&isFile=true)。

- **QKV 融合投影**：将 Q、K、V 三个投影合并为一次矩阵乘，减少 kernel launch 与通信开销。关键代码：[linear.py:L87-L118](nanovllm%2Fmodels%2Fnanovllm%2Flayers%2Flinear.py#L87-L118&isFile=true)（`QKVParallelLinear`）。

- **Gate/Up 融合的 SwiGLU MLP**：将 `gate_proj` 与 `up_proj` 合并为 `gate_up_proj`，再经 `SiluAndMul` 融合激活。关键代码：[qwen3.py:L99-L124](nanovllm%2Fmodels%2Fnanovllm%2Fmodels%2Fqwen3.py#L99-L124&isFile=true)、[activation.py:L6-L11](nanovllm%2Fmodels%2Fnanovllm%2Fmodels%2Fqwen3.py#L99-L124&isFile=true)。

- **RMSNorm 与残差融合**：提供 `rms_forward` 与 `add_rms_forward` 两种模式，后者将残差加法与归一化融合，减少显存读写。关键代码：[layernorm.py:L5-L46](nanovllm%2Fmodels%2Fnanovllm%2Flayers%2Flayernorm.py#L5-L46&isFile=true)。

- **旋转位置编码（RoPE）**：预计算 cos/sin 缓存，支持任意 `positions` 索引。关键代码：[rotary_embedding.py:L19-L63](nanovllm%2Fmodels%2Fnanovllm%2Flayers%2Frotary_embedding.py#L19-L63&isFile=true)。

- **PagedAttention KV 缓存写入**：通过 Triton kernel 按 `slot_mapping` 将 K/V 散射写入分页缓存。关键代码：[attention.py:L11-L41](nanovllm%2Fmodels%2Fnanovllm%2Flayers%2Fattention.py#L11-L41&isFile=true)。

- **FlashAttention 双路径注意力**：prefill 使用 `flash_attn_varlen_func`（支持 prefix cache），decode 使用 `flash_attn_with_kvcache`。关键代码：[attention.py:L60-L77](nanovllm%2Fmodels%2Fnanovllm%2Flayers%2Fattention.py#L60-L77&isFile=true)。

- **词表并行嵌入与 LM Head**：将词表按 TP 切分，前向时通过 mask + all_reduce 完成分布式 embedding；LM Head 通过 gather 汇总 logits。关键代码：[embed_head.py:L9-L68](nanovllm%2Fmodels%2Fnanovllm%2Flayers%2Fembed_head.py#L9-L68&isFile=true)。

- **张量并行线性层族**：提供 `ReplicatedLinear`、`ColumnParallelLinear`、`MergedColumnParallelLinear`、`QKVParallelLinear`、`RowParallelLinear` 五种切分策略。关键代码：[linear.py:L12-L144](nanovllm%2Fmodels%2Fnanovllm%2Flayers%2Flinear.py#L12-L144&isFile=true)。

- **随机采样**：基于 Gumbel-Max 技巧的采样器，支持温度缩放。关键代码：[sampler.py:L5-L11](nanovllm%2Fmodels%2Fnanovllm%2Flayers%2Fsampler.py#L5-L11&isFile=true)。


### 3.4.3 模块的文件夹详细结构及功能介绍

```
nanovllm/
├── models/                          # 模型定义目录：承载具体 LLM 结构
│   └── qwen3.py                     # Qwen3 模型完整实现（Attention/MLP/DecoderLayer/Model/ForCausalLM）
│                                    # 功能：定义 Qwen3 的 Transformer 结构，组装 layers 中的并行层
│
└── layers/                          # 神经网络层目录：可复用的并行算子与基础层
    ├── activation.py                # 激活函数层：SiluAndMul（SwiGLU 融合激活）
    ├── attention.py                 # 注意力层：Attention + Triton KV 缓存写入 kernel
    ├── embed_head.py                # 嵌入与输出头：VocabParallelEmbedding、ParallelLMHead
    ├── layernorm.py                 # 归一化层：RMSNorm（含残差融合）
    ├── linear.py                    # 线性层族：5 种张量并行线性层
    ├── rotary_embedding.py          # 旋转位置编码：RotaryEmbedding + apply_rotary_emb
    └── sampler.py                   # 采样器：基于 Gumbel-Max 的随机采样
```

**目录功能总结**：

- **`models/`**：面向具体模型（当前为 Qwen3），将 `layers/` 中的通用组件组装成完整的 Transformer 结构，并暴露 `forward` 与 `compute_logits` 两个对外接口。
- **`layers/`**：提供与具体模型解耦的**可复用并行神经网络层**，每个文件聚焦一类算子（线性、归一化、注意力、嵌入、位置编码、激活、采样），便于扩展到其他模型（如 Llama、Qwen2 等）。


### 3.4.4 架构与设计图谱

#### 3.4.4.1 类图 (Class Diagram)

```plantuml
@startuml
skinparam classAttributeIconSize 0
skinparam defaultFontName "Microsoft YaHei"

package "nanovllm.models" {
    class Qwen3ForCausalLM {
        +packed_modules_mapping: dict
        +model: Qwen3Model
        +lm_head: ParallelLMHead
        +forward(input_ids: Tensor, positions: Tensor): Tensor
        +compute_logits(hidden_states: Tensor): Tensor
    }
    class Qwen3Model {
        +embed_tokens: VocabParallelEmbedding
        +layers: ModuleList
        +norm: RMSNorm
        +forward(input_ids: Tensor, positions: Tensor): Tensor
    }
    class Qwen3DecoderLayer {
        +self_attn: Qwen3Attention
        +mlp: Qwen3MLP
        +input_layernorm: RMSNorm
        +post_attention_layernorm: RMSNorm
        +forward(positions: Tensor, hidden_states: Tensor, residual: Tensor): Tuple
    }
    class Qwen3Attention {
        +qkv_proj: QKVParallelLinear
        +o_proj: RowParallelLinear
        +rotary_emb: RotaryEmbedding
        +attn: Attention
        +q_norm: RMSNorm
        +k_norm: RMSNorm
        +forward(positions: Tensor, hidden_states: Tensor): Tensor
    }
    class Qwen3MLP {
        +gate_up_proj: MergedColumnParallelLinear
        +down_proj: RowParallelLinear
        +act_fn: SiluAndMul
        +forward(x: Tensor): Tensor
    }
}

package "nanovllm.layers" {
    class LinearBase {
        +tp_dim: int
        +tp_rank: int
        +tp_size: int
        +weight: Parameter
        +bias: Parameter
        +forward(x: Tensor): Tensor
    }
    class ReplicatedLinear {
        +weight_loader(param: Parameter, loaded_weight: Tensor): void
        +forward(x: Tensor): Tensor
    }
    class ColumnParallelLinear {
        +weight_loader(param: Parameter, loaded_weight: Tensor): void
        +forward(x: Tensor): Tensor
    }
    class MergedColumnParallelLinear {
        +output_sizes: list
        +weight_loader(param: Parameter, loaded_weight: Tensor, loaded_shard_id: int): void
    }
    class QKVParallelLinear {
        +head_size: int
        +num_heads: int
        +num_kv_heads: int
        +weight_loader(param: Parameter, loaded_weight: Tensor, loaded_shard_id: str): void
    }
    class RowParallelLinear {
        +weight_loader(param: Parameter, loaded_weight: Tensor): void
        +forward(x: Tensor): Tensor
    }
    class RMSNorm {
        +eps: float
        +weight: Parameter
        +rms_forward(x: Tensor): Tensor
        +add_rms_forward(x: Tensor, residual: Tensor): Tuple
        +forward(x: Tensor, residual: Tensor): Union
    }
    class SiluAndMul {
        +forward(x: Tensor): Tensor
    }
    class RotaryEmbedding {
        +head_size: int
        +cos_sin_cache: Tensor
        +forward(positions: Tensor, query: Tensor, key: Tensor): Tuple
    }
    class Attention {
        +num_heads: int
        +head_dim: int
        +scale: float
        +num_kv_heads: int
        +k_cache: Tensor
        +v_cache: Tensor
        +forward(q: Tensor, k: Tensor, v: Tensor): Tensor
    }
    class VocabParallelEmbedding {
        +tp_rank: int
        +tp_size: int
        +num_embeddings: int
        +num_embeddings_per_partition: int
        +vocab_start_idx: int
        +vocab_end_idx: int
        +weight: Parameter
        +weight_loader(param: Parameter, loaded_weight: Tensor): void
        +forward(x: Tensor): Tensor
    }
    class ParallelLMHead {
        +forward(x: Tensor): Tensor
    }
    class Sampler {
        +forward(logits: Tensor, temperatures: Tensor): Tensor
    }
}

Qwen3ForCausalLM *-- Qwen3Model
Qwen3ForCausalLM *-- ParallelLMHead
Qwen3Model *-- VocabParallelEmbedding
Qwen3Model *-- RMSNorm
Qwen3Model *-- "N" Qwen3DecoderLayer
Qwen3DecoderLayer *-- Qwen3Attention
Qwen3DecoderLayer *-- Qwen3MLP
Qwen3DecoderLayer *-- RMSNorm
Qwen3Attention *-- QKVParallelLinear
Qwen3Attention *-- RowParallelLinear
Qwen3Attention *-- RotaryEmbedding
Qwen3Attention *-- Attention
Qwen3Attention *-- RMSNorm
Qwen3MLP *-- MergedColumnParallelLinear
Qwen3MLP *-- RowParallelLinear
Qwen3MLP *-- SiluAndMul

LinearBase <|-- ReplicatedLinear
LinearBase <|-- ColumnParallelLinear
LinearBase <|-- RowParallelLinear
ColumnParallelLinear <|-- MergedColumnParallelLinear
ColumnParallelLinear <|-- QKVParallelLinear
VocabParallelEmbedding <|-- ParallelLMHead

@enduml
```

**类图补充说明**：

- **组合关系（`*--`）**：`Qwen3ForCausalLM` 组合 `Qwen3Model` 与 `ParallelLMHead`，`Qwen3Model` 组合 N 个 `Qwen3DecoderLayer`，体现 Transformer 的层次化组装。
- **继承关系（`<|--`）**：`LinearBase` 作为抽象基类，派生出 5 种并行线性层；`ColumnParallelLinear` 进一步派生出 `MergedColumnParallelLinear` 与 `QKVParallelLinear`，实现"列切分"语义的复用。`ParallelLMHead` 继承 `VocabParallelEmbedding`，复用词表切分逻辑。
- **单一职责**：每个类只负责一类算子（如 `SiluAndMul` 只做激活，`RMSNorm` 只做归一化），符合 SRP。
- **开闭原则**：新增模型（如 Llama）只需在 `models/` 下新增文件，复用 `layers/` 中的组件，无需修改现有层。

**方法清单表格**（针对 public 方法 ≥ 5 的类）：

| 类名 | 方法签名 | 功能简述 | 所在文件 |
|------|----------|----------|----------|
| Qwen3Attention | `__init__(hidden_size: int, num_heads: int, num_kv_heads: int, max_position: int, head_dim: int, rms_norm_eps: float, qkv_bias: bool, rope_theta: float, rope_scaling: dict): None` | 初始化 QKV 投影、输出投影、RoPE、Attention、QK-Norm | [qwen3.py](nanovllm%2Fmodels%2Fnanovllm%2Fmodels%2Fqwen3.py#L15-L77&isFile=true) |
| Qwen3Attention | `forward(positions: Tensor, hidden_states: Tensor): Tensor` | QKV 投影 → 切分 → QK-Norm → RoPE → Attention → 输出投影 | [qwen3.py](nanovllm%2Fmodels%2Fnanovllm%2Fmodels%2Fqwen3.py#L79-L96&isFile=true) |
| Qwen3MLP | `__init__(hidden_size: int, intermediate_size: int, hidden_act: str): None` | 初始化 gate_up 融合投影、down 投影、SiluAndMul | [qwen3.py](nanovllm%2Fmodels%2Fnanovllm%2Fmodels%2Fqwen3.py#L101-L118&isFile=true) |
| Qwen3MLP | `forward(x: Tensor): Tensor` | gate_up 投影 → SwiGLU 激活 → down 投影 | [qwen3.py](nanovllm%2Fmodels%2Fnanovllm%2Fmodels%2Fqwen3.py#L120-L124&isFile=true) |
| Qwen3DecoderLayer | `__init__(config: Qwen3Config): None` | 组装 Attention、MLP、两个 RMSNorm | [qwen3.py](nanovllm%2Fmodels%2Fnanovllm%2Fmodels%2Fqwen3.py#L129-L153&isFile=true) |
| Qwen3DecoderLayer | `forward(positions: Tensor, hidden_states: Tensor, residual: Tensor): Tuple[Tensor, Tensor]` | Pre-Norm 结构：LN → Attn → LN → MLP，残差流式传递 | [qwen3.py](nanovllm%2Fmodels%2Fnanovllm%2Fmodels%2Fqwen3.py#L155-L167&isFile=true) |
| Qwen3Model | `__init__(config: Qwen3Config): None` | 初始化词嵌入、N 层 Decoder、最终 RMSNorm | [qwen3.py](nanovllm%2Fmodels%2Fnanovllm%2Fmodels%2Fqwen3.py#L172-L183&isFile=true) |
| Qwen3Model | `forward(input_ids: Tensor, positions: Tensor): Tensor` | 嵌入 → N 层循环 → 最终归一化 | [qwen3.py](nanovllm%2Fmodels%2Fnanovllm%2Fmodels%2Fqwen3.py#L185-L196&isFile=true) |
| Qwen3ForCausalLM | `__init__(config: Qwen3Config): None` | 初始化 Model 与 LM Head，支持 tie_word_embeddings | [qwen3.py](nanovllm%2Fmodels%2Fnanovllm%2Fmodels%2Fqwen3.py#L208-L218&isFile=true) |
| Qwen3ForCausalLM | `forward(input_ids: Tensor, positions: Tensor): Tensor` | 委托给 Qwen3Model | [qwen3.py](nanovllm%2Fmodels%2Fnanovllm%2Fmodels%2Fqwen3.py#L220-L225&isFile=true) |
| Qwen3ForCausalLM | `compute_logits(hidden_states: Tensor): Tensor` | 通过 LM Head 计算 logits | [qwen3.py](nanovllm%2Fmodels%2Fnanovllm%2Fmodels%2Fqwen3.py#L227-L232&isFile=true) |
| LinearBase | `__init__(input_size: int, output_size: int, bias: bool, tp_dim: int): None` | 初始化权重、bias、TP 元信息、绑定 weight_loader | [linear.py](nanovllm%2Fmodels%2Fnanovllm%2Flayers%2Flinear.py#L14-L28&isFile=true) |
| LinearBase | `forward(x: Tensor): Tensor` | 抽象方法，由子类实现 | [linear.py](nanovllm%2Fmodels%2Fnanovllm%2Flayers%2Flinear.py#L30-L31&isFile=true) |
| ColumnParallelLinear | `weight_loader(param: Parameter, loaded_weight: Tensor): void` | 按 tp_dim 切分加载权重 | [linear.py](nanovllm%2Fmodels%2Fnanovllm%2Flayers%2Flinear.py#L57-L62&isFile=true) |
| ColumnParallelLinear | `forward(x: Tensor): Tensor` | 本地 F.linear | [linear.py](nanovllm%2Fmodels%2Fnanovllm%2Flayers%2Flinear.py#L64-L65&isFile=true) |
| MergedColumnParallelLinear | `weight_loader(param: Parameter, loaded_weight: Tensor, loaded_shard_id: int): void` | 按 shard_id 定位偏移加载 | [linear.py](nanovllm%2Fmodels%2Fnanovllm%2Flayers%2Flinear.py#L78-L84&isFile=true) |
| QKVParallelLinear | `weight_loader(param: Parameter, loaded_weight: Tensor, loaded_shard_id: str): void` | 按 q/k/v 定位偏移加载 | [linear.py](nanovllm%2Fmodels%2Fnanovllm%2Flayers%2Flinear.py#L103-L118&isFile=true) |
| RowParallelLinear | `weight_loader(param: Parameter, loaded_weight: Tensor): void` | 按 tp_dim=1 切分加载 | [linear.py](nanovllm%2Fmodels%2Fnanovllm%2Flayers%2Flinear.py#L129-L138&isFile=true) |
| RowParallelLinear | `forward(x: Tensor): Tensor` | 本地 F.linear + all_reduce | [linear.py](nanovllm%2Fmodels%2Fnanovllm%2Flayers%2Flinear.py#L140-L144&isFile=true) |
| RMSNorm | `rms_forward(x: Tensor): Tensor` | 纯 RMSNorm | [layernorm.py](nanovllm%2Fmodels%2Fnanovllm%2Flayers%2Flayernorm.py#L14-L23&isFile=true) |
| RMSNorm | `add_rms_forward(x: Tensor, residual: Tensor): Tuple[Tensor, Tensor]` | 残差加法 + RMSNorm 融合 | [layernorm.py](nanovllm%2Fmodels%2Fnanovllm%2Flayers%2Flayernorm.py#L25-L37&isFile=true) |
| RMSNorm | `forward(x: Tensor, residual: Tensor): Union[Tensor, Tuple]` | 分派到 rms_forward 或 add_rms_forward | [layernorm.py](nanovllm%2Fmodels%2Fnanovllm%2Flayers%2Flayernorm.py#L39-L46&isFile=true) |
| VocabParallelEmbedding | `weight_loader(param: Parameter, loaded_weight: Tensor): void` | 按 tp_rank 切分词表加载 | [embed_head.py](nanovllm%2Fmodels%2Fnanovllm%2Flayers%2Fembed_head.py#L28-L33&isFile=true) |
| VocabParallelEmbedding | `forward(x: Tensor): Tensor` | mask + embedding + all_reduce | [embed_head.py](nanovllm%2Fmodels%2Fnanovllm%2Flayers%2Fembed_head.py#L35-L43&isFile=true) |
| ParallelLMHead | `forward(x: Tensor): Tensor` | prefill 取末位 → linear → gather | [embed_head.py](nanovllm%2Fmodels%2Fnanovllm%2Flayers%2Fembed_head.py#L58-L68&isFile=true) |
| Attention | `forward(q: Tensor, k: Tensor, v: Tensor): Tensor` | KV 写入 → prefill/decode 双路径 FlashAttention | [attention.py](nanovllm%2Fmodels%2Fnanovllm%2Flayers%2Fattention.py#L60-L77&isFile=true) |
| RotaryEmbedding | `forward(positions: Tensor, query: Tensor, key: Tensor): Tuple[Tensor, Tensor]` | 查表 cos/sin → 应用旋转 | [rotary_embedding.py](nanovllm%2Fmodels%2Fnanovllm%2Flayers%2Frotary_embedding.py#L42-L53&isFile=true) |

#### 3.4.4.2 关键时序图 (Key Sequence Diagram)

以下时序图展示 **Prefill 阶段一次完整前向**（`Qwen3ForCausalLM.forward` → `compute_logits`）的调用链，这是模块最具价值的对外接口场景。

```plantuml
@startuml
skinparam defaultFontName "Microsoft YaHei"
actor "Engine/Runner" as Engine
participant "Qwen3ForCausalLM" as LM
participant "Qwen3Model" as Model
participant "VocabParallelEmbedding" as Emb
participant "Qwen3DecoderLayer" as Layer
participant "RMSNorm" as Norm
participant "Qwen3Attention" as Attn
participant "QKVParallelLinear" as QKV
participant "RotaryEmbedding" as RoPE
participant "Attention" as CoreAttn
participant "Qwen3MLP" as MLP
participant "ParallelLMHead" as Head
participant "Context" as Ctx

Engine -> LM : forward(input_ids, positions)
LM -> Model : forward(input_ids, positions)
Model -> Emb : forward(input_ids)
Emb -> Emb : mask + F.embedding
Emb -> Emb : dist.all_reduce(y)
Emb --> Model : hidden_states
loop 每层 DecoderLayer
    Model -> Layer : forward(positions, hidden_states, residual)
    Layer -> Norm : add_rms_forward(hidden_states, residual)
    Norm --> Layer : (normed, residual)
    Layer -> Attn : forward(positions, normed)
    Attn -> QKV : forward(hidden_states)
    QKV --> Attn : qkv
    Attn -> Attn : split + view + q_norm/k_norm
    Attn -> RoPE : forward(positions, q, k)
    RoPE --> Attn : (q_rot, k_rot)
    Attn -> CoreAttn : forward(q, k, v)
    CoreAttn -> Ctx : get_context()
    Ctx --> CoreAttn : context
    CoreAttn -> CoreAttn : store_kvcache(k, v, ...)
    CoreAttn -> CoreAttn : flash_attn_varlen_func(...)
    CoreAttn --> Attn : o
    Attn -> Attn : o_proj(o.flatten)
    Attn --> Layer : attn_out
    Layer -> Norm : add_rms_forward(attn_out, residual)
    Norm --> Layer : (normed2, residual2)
    Layer -> MLP : forward(normed2)
    MLP -> MLP : gate_up_proj → SiluAndMul → down_proj
    MLP --> Layer : mlp_out
    Layer --> Model : (mlp_out, residual2)
end
Model -> Norm : forward(hidden_states, residual)
Norm --> Model : final_hidden
Model --> LM : hidden_states
Engine -> LM : compute_logits(hidden_states)
LM -> Head : forward(hidden_states)
Head -> Ctx : get_context()
Head -> Head : 取 last_indices → F.linear → gather
Head --> LM : logits
LM --> Engine : logits
@enduml
```

**时序图补充说明**：

- **同步调用模式**：所有调用均为同步阻塞式，符合 PyTorch 的 eager 执行模型；`@torch.compile` 装饰的方法（如 `RMSNorm.rms_forward`、`RotaryEmbedding.forward`、`SiluAndMul.forward`）在首次调用时触发图编译，后续调用走编译后的图。
- **职责划分清晰**：`Qwen3ForCausalLM` 只负责组装与转发，`Qwen3Model` 负责层次循环，`Qwen3DecoderLayer` 负责 Pre-Norm 残差结构，`Qwen3Attention` 负责注意力子块，`Attention` 负责与 FlashAttention 及 KV 缓存交互。
- **性能考量**：
- **残差流式传递**：`Qwen3DecoderLayer.forward` 通过 `(hidden_states, residual)` 二元组在层间传递，避免每层都显式做 `hidden + residual` 的独立 kernel，将加法融合进 `add_rms_forward`（[layernorm.py:L25-L37](nanovllm%2Fmodels%2Fnanovllm%2Flayers%2Flayernorm.py#L25-L37&isFile=true)）。
  - **融合投影**：`QKVParallelLinear` 与 `MergedColumnParallelLinear` 将多次小矩阵乘合并为一次大矩阵乘，减少 kernel launch 与 TP 通信次数。
- **Prefill 阶段 LM Head 只算末位**：`ParallelLMHead.forward` 在 prefill 时通过 `cu_seqlens_q[1:] - 1` 只取每条序列的最后一个 token 计算 logits（[embed_head.py:L58-L68](nanovllm%2Fmodels%2Fnanovllm%2Flayers%2Fembed_head.py#L58-L68&isFile=true)），大幅减少计算量。

#### 3.4.4.3 核心逻辑流程图/活动图 (Core Logic Flowchart/Activity Diagram)

以下活动图描绘 `Attention.forward` 中最复杂的逻辑——**根据 prefill/decode 与 prefix cache 状态选择不同注意力路径**（[attention.py:L60-L77](nanovllm%2Fmodels%2Fnanovllm%2Flayers%2Fattention.py#L60-L77&isFile=true)）。

```plantuml
@startuml
skinparam defaultFontName "Microsoft YaHei"
start
:Attention.forward(q, k, v);
:context = get_context();
:k_cache, v_cache = self.k_cache, self.v_cache;
if (k_cache.numel() 且 v_cache.numel() ?) then (是)
    :store_kvcache(k, v, k_cache, v_cache, context.slot_mapping);
    note right
      调用 Triton kernel
      按 slot_mapping 散射写入
      slot == -1 时跳过（padding）
    end note
else (否)
endif
if (context.is_prefill ?) then (是)
    if (context.block_tables 不为 None ?) then (是，prefix cache)
        :k, v = k_cache, v_cache;
        note right: 复用已缓存的历史 KV
    else (否)
    endif
    :o = flash_attn_varlen_func(
      q, k, v,
      max_seqlen_q, cu_seqlens_q,
      max_seqlen_k, cu_seqlens_k,
      softmax_scale, causal=True,
      block_table);
    note right: 变长序列打包计算
else (否，decode)
    :o = flash_attn_with_kvcache(
      q.unsqueeze(1), k_cache, v_cache,
      cache_seqlens=context.context_lens,
      block_table=context.block_tables,
      softmax_scale, causal=True);
    note right: 单 token 查询 + 分页 KV
endif
:return o;
stop
@enduml
```

**活动图补充说明**：

- **健壮性**：`store_kvcache_kernel` 中对 `slot == -1` 的早退处理（[attention.py:L24](nanovllm%2Fmodels%2Fnanovllm%2Flayers%2Fattention.py#L24&isFile=true)）保证 padding token 不会污染缓存。
- **效率**：prefill 与 decode 分别使用 FlashAttention 的两个专用 kernel，避免用同一 kernel 处理两种差异极大的负载；prefix cache 场景下直接复用 `k_cache/v_cache` 作为 K/V 输入，避免重复计算历史 KV。
- **状态耦合**：整个分支逻辑依赖 `Context` 的 `is_prefill`、`block_tables`、`cu_seqlens_q`、`context_lens` 等字段，这些字段由引擎侧在每次前向之前设置。

#### 3.4.4.4 实体关系图 (ER Diagram)

根据代码分析，该模块**不涉及持久化实体**（无数据库、ORM 模型或类似结构），所有状态均为内存中的张量或 `Context` 全局对象。故无 ER 图。


### 3.4.5 功能与用例分析

- **功能 1：完整模型前向推理**
  - **功能描述**：从 `input_ids` 与 `positions` 出发，经过嵌入、N 层 Transformer、最终归一化，输出 `hidden_states`，再经 LM Head 得到 `logits`。
  - **典型用例**：推理引擎在 prefill 阶段一次性处理整批 prompt，得到每条序列末位的 logits 用于采样首个生成 token。
- **实现入口**：[Qwen3ForCausalLM.forward](nanovllm%2Fmodels%2Fnanovllm%2Fmodels%2Fqwen3.py#L220-L225&isFile=true)、[Qwen3ForCausalLM.compute_logits](nanovllm%2Fmodels%2Fnanovllm%2Fmodels%2Fqwen3.py#L220-L225&isFile=true)。

- **功能 2：张量并行线性层**
  - **功能描述**：将线性层权重按列或行切分到多张 GPU，通过 `all_reduce` 或本地计算完成分布式矩阵乘。
  - **典型用例**：在 8 卡 TP=8 部署下，`QKVParallelLinear` 将 Q/K/V 权重按 head 切分，每卡只持有 1/8 的 head。
- **实现入口**：[ColumnParallelLinear](nanovllm%2Fmodels%2Fnanovllm%2Flayers%2Flinear.py#L49-L65&isFile=true)、[RowParallelLinear](nanovllm%2Fmodels%2Fnanovllm%2Flayers%2Flinear.py#L49-L65&isFile=true)、[QKVParallelLinear](nanovllm%2Fmodels%2Fnanovllm%2Flayers%2Flinear.py#L49-L65&isFile=true)。

- **功能 3：PagedAttention KV 缓存**
  - **功能描述**：将 K/V 按 `slot_mapping` 散射写入分页缓存，供 decode 阶段按 `block_tables` 索引。
  - **典型用例**：decode 阶段每步只生成 1 个 token，需将新 K/V 追加到缓存，并从缓存中读取全部历史 KV 参与注意力。
- **实现入口**：[store_kvcache](nanovllm%2Fmodels%2Fnanovllm%2Flayers%2Fattention.py#L34-L41&isFile=true)、[Attention.forward](nanovllm%2Fmodels%2Fnanovllm%2Flayers%2Fattention.py#L34-L41&isFile=true)。

- **功能 4：词表并行嵌入与 LM Head**
  - **功能描述**：将词表按 TP 切分，前向时通过 mask + all_reduce 完成分布式 embedding；LM Head 通过 gather 汇总各卡 logits。
  - **典型用例**：TP=8 时，每卡只持有 1/8 词表的 embedding 权重，输入 token 落在本卡区间才参与计算。
- **实现入口**：[VocabParallelEmbedding.forward](nanovllm%2Fmodels%2Fnanovllm%2Flayers%2Fembed_head.py#L35-L43&isFile=true)、[ParallelLMHead.forward](nanovllm%2Fmodels%2Fnanovllm%2Flayers%2Fembed_head.py#L35-L43&isFile=true)。

- **功能 5：RMSNorm 与残差融合**
  - **功能描述**：提供纯 RMSNorm 与"残差加法 + RMSNorm"融合两种模式，减少显存读写。
  - **典型用例**：DecoderLayer 中每次 LN 前都需要 `hidden + residual`，融合后只需一次 kernel。
- **实现入口**：[RMSNorm.forward](nanovllm%2Fmodels%2Fnanovllm%2Flayers%2Flayernorm.py#L39-L46&isFile=true)。

- **功能 6：RoPE 位置编码**
  - **功能描述**：预计算 cos/sin 缓存，按 `positions` 索引后对 Q/K 应用旋转。
  - **典型用例**：任意 batch 中不同序列的 `positions` 各不相同，通过索引缓存实现批量 RoPE。
- **实现入口**：[RotaryEmbedding.forward](nanovllm%2Fmodels%2Fnanovllm%2Flayers%2Frotary_embedding.py#L42-L53&isFile=true)、[get_rope](nanovllm%2Fmodels%2Fnanovllm%2Flayers%2Frotary_embedding.py#L42-L53&isFile=true)。

- **功能 7：随机采样**
  - **功能描述**：基于 Gumbel-Max 技巧，从 logits 中按温度缩放后采样 token。
  - **典型用例**：生成阶段每步从 logits 采样下一个 token。
- **实现入口**：[Sampler.forward](nanovllm%2Fmodels%2Fnanovllm%2Flayers%2Fsampler.py#L7-L11&isFile=true)。


### 3.4.6 接口设计

#### 3.4.6.1 对外接口 (Public APIs)

**接口 1：`Qwen3ForCausalLM`**

| 项目 | 内容 |
|------|------|
| 接口名称 | `Qwen3ForCausalLM` |
| 文件位置 | [qwen3.py:L199-L232](nanovllm%2Fmodels%2Fnanovllm%2Fmodels%2Fqwen3.py#L199-L232&isFile=true) |
| 功能概述 | Qwen3 因果语言模型的顶层封装，对外暴露前向与 logits 计算两个接口 |
| 参数列表 | `config: Qwen3Config`（构造参数，必需，HuggingFace 配置对象） |
| 返回值 | 构造返回实例；`forward` 返回 `hidden_states: Tensor`；`compute_logits` 返回 `logits: Tensor` |
| 异常处理 | 构造时若 `config.tie_word_embeddings=True`，直接共享 `embed_tokens.weight`；无显式异常抛出 |

**接口 2：`Qwen3ForCausalLM.forward`**

| 项目 | 内容 |
|------|------|
| 接口名称 | `forward(input_ids: Tensor, positions: Tensor): Tensor` |
| 文件位置 | [qwen3.py:L220-L225](nanovllm%2Fmodels%2Fnanovllm%2Fmodels%2Fqwen3.py#L220-L225&isFile=true) |
| 功能概述 | 执行完整前向，返回最终 `hidden_states` |
| 参数列表 | `input_ids: Tensor`（必需，形状 `[num_tokens]`，token id）；`positions: Tensor`（必需，形状 `[num_tokens]`，位置索引） |
| 返回值 | `Tensor`，形状 `[num_tokens, hidden_size]` |
| 异常处理 | 无显式异常；依赖上游保证 `input_ids` 在 `[0, vocab_size)` 范围内 |

**接口 3：`Qwen3ForCausalLM.compute_logits`**

| 项目 | 内容 |
|------|------|
| 接口名称 | `compute_logits(hidden_states: Tensor): Tensor` |
| 文件位置 | [qwen3.py:L227-L232](nanovllm%2Fmodels%2Fnanovllm%2Fmodels%2Fqwen3.py#L227-L232&isFile=true) |
| 功能概述 | 通过 LM Head 计算 logits；prefill 时只算每条序列末位 |
| 参数列表 | `hidden_states: Tensor`（必需，形状 `[num_tokens, hidden_size]`） |
| 返回值 | `Tensor`，prefill 时形状 `[batch_size, vocab_size]`，decode 时形状 `[batch_size, vocab_size]` |
| 异常处理 | 无显式异常；TP>1 时非 rank0 返回 `None` |

**接口 4：`Attention.forward`**

| 项目 | 内容 |
|------|------|
| 接口名称 | `forward(q: Tensor, k: Tensor, v: Tensor): Tensor` |
| 文件位置 | [attention.py:L60-L77](nanovllm%2Fmodels%2Fnanovllm%2Flayers%2Fattention.py#L60-L77&isFile=true) |
| 功能概述 | 执行 KV 缓存写入与 FlashAttention 计算 |
| 参数列表 | `q: Tensor`（必需，`[num_tokens, num_heads, head_dim]`）；`k: Tensor`（必需，`[num_tokens, num_kv_heads, head_dim]`）；`v: Tensor`（必需，同 k） |
| 返回值 | `Tensor`，`[num_tokens, num_heads, head_dim]` |
| 异常处理 | 依赖 `get_context()` 返回非空 `Context`；`store_kvcache` 中有 4 处 `assert` 校验 stride 与形状（[attention.py:L36-L39](nanovllm%2Fmodels%2Fnanovllm%2Flayers%2Fattention.py#L36-L39&isFile=true)） |

**接口 5：`store_kvcache`**

| 项目 | 内容 |
|------|------|
| 接口名称 | `store_kvcache(key: Tensor, value: Tensor, k_cache: Tensor, v_cache: Tensor, slot_mapping: Tensor): void` |
| 文件位置 | [attention.py:L34-L41](nanovllm%2Fmodels%2Fnanovllm%2Flayers%2Fattention.py#L34-L41&isFile=true) |
| 功能概述 | 将 K/V 按 `slot_mapping` 散射写入分页缓存 |
| 参数列表 | `key: Tensor`（必需，`[N, num_heads, head_dim]`）；`value: Tensor`（必需，同 key）；`k_cache: Tensor`（必需，`[num_blocks, block_size, D]`）；`v_cache: Tensor`（必需，同 k_cache）；`slot_mapping: Tensor`（必需，`[N]`，-1 表示跳过） |
| 返回值 | 无 |
| 异常处理 | 4 处 `assert` 校验 stride 连续性与形状匹配（[attention.py:L36-L39](nanovllm%2Fmodels%2Fnanovllm%2Flayers%2Fattention.py#L36-L39&isFile=true)） |

**接口 6：`VocabParallelEmbedding.forward`**

| 项目 | 内容 |
|------|------|
| 接口名称 | `forward(x: Tensor): Tensor` |
| 文件位置 | [embed_head.py:L35-L43](nanovllm%2Fmodels%2Fnanovllm%2Flayers%2Fembed_head.py#L35-L43&isFile=true) |
| 功能概述 | 分布式词嵌入，TP>1 时通过 mask + all_reduce 完成 |
| 参数列表 | `x: Tensor`（必需，`[num_tokens]`，token id） |
| 返回值 | `Tensor`，`[num_tokens, embedding_dim]` |
| 异常处理 | 构造时 `assert num_embeddings % tp_size == 0`（[embed_head.py:L20](nanovllm%2Fmodels%2Fnanovllm%2Flayers%2Fembed_head.py#L20&isFile=true)） |

**接口 7：`ParallelLMHead.forward`**

| 项目 | 内容 |
|------|------|
| 接口名称 | `forward(x: Tensor): Tensor` |
| 文件位置 | [embed_head.py:L58-L68](nanovllm%2Fmodels%2Fnanovllm%2Flayers%2Fembed_head.py#L58-L68&isFile=true) |
| 功能概述 | 计算 logits，prefill 时只取末位，TP>1 时 gather 汇总 |
| 参数列表 | `x: Tensor`（必需，`[num_tokens, hidden_size]`） |
| 返回值 | `Tensor`，rank0 返回 `[batch_size, vocab_size]`，其他 rank 返回 `None` |
| 异常处理 | 构造时 `assert not bias`（[embed_head.py:L54](nanovllm%2Fmodels%2Fnanovllm%2Flayers%2Fembed_head.py#L54&isFile=true)） |

**接口 8：`RMSNorm.forward`**

| 项目 | 内容 |
|------|------|
| 接口名称 | `forward(x: Tensor, residual: Tensor = None): Union[Tensor, Tuple[Tensor, Tensor]]` |
| 文件位置 | [layernorm.py:L39-L46](nanovllm%2Fmodels%2Fnanovllm%2Flayers%2Flayernorm.py#L39-L46&isFile=true) |
| 功能概述 | 纯 RMSNorm 或残差融合 RMSNorm |
| 参数列表 | `x: Tensor`（必需）；`residual: Tensor`（可选，为 None 时走 `rms_forward`） |
| 返回值 | `residual is None` 时返回 `Tensor`；否则返回 `(normed, new_residual)` |
| 异常处理 | 无显式异常 |

**接口 9：`RotaryEmbedding.forward`**

| 项目 | 内容 |
|------|------|
| 接口名称 | `forward(positions: Tensor, query: Tensor, key: Tensor): Tuple[Tensor, Tensor]` |
| 文件位置 | [rotary_embedding.py:L42-L53](nanovllm%2Fmodels%2Fnanovllm%2Flayers%2Frotary_embedding.py#L42-L53&isFile=true) |
| 功能概述 | 按 `positions` 索引 cos/sin 缓存，对 Q/K 应用旋转 |
| 参数列表 | `positions: Tensor`（必需，`[num_tokens]`）；`query: Tensor`（必需）；`key: Tensor`（必需） |
| 返回值 | `(query_rot, key_rot)` |
| 异常处理 | 构造时 `assert rotary_dim == head_size`（[rotary_embedding.py:L30](nanovllm%2Fmodels%2Fnanovllm%2Flayers%2Frotary_embedding.py#L30&isFile=true)） |

**接口 10：`Sampler.forward`**

| 项目 | 内容 |
|------|------|
| 接口名称 | `forward(logits: Tensor, temperatures: Tensor): Tensor` |
| 文件位置 | [sampler.py:L7-L11](nanovllm%2Fmodels%2Fnanovllm%2Flayers%2Fsampler.py#L7-L11&isFile=true) |
| 功能概述 | 基于 Gumbel-Max 的随机采样 |
| 参数列表 | `logits: Tensor`（必需，`[batch, vocab]`）；`temperatures: Tensor`（必需，`[batch]`） |
| 返回值 | `Tensor`，`[batch]`，采样得到的 token id |
| 异常处理 | 无显式异常；`clamp_min_(1e-10)` 防止除零 |

#### 3.4.6.2 内部关键交互 (Key Internal Interactions)

1. **`Qwen3DecoderLayer` ↔ `RMSNorm` 的残差流式交互**：`Qwen3DecoderLayer.forward` 通过 `(hidden_states, residual)` 二元组在层间传递，`RMSNorm.add_rms_forward` 同时完成"残差加法 + 归一化"并返回新的 residual（[qwen3.py:L155-L167](nanovllm%2Fmodels%2Fnanovllm%2Fmodels%2Fqwen3.py#L155-L167&isFile=true)、[layernorm.py:L25-L37](nanovllm%2Fmodels%2Fnanovllm%2Fmodels%2Fqwen3.py#L155-L167&isFile=true)）。这是关键交互，因为它将两次显存读写融合为一次，是 Pre-Norm 结构高效实现的核心。

2. **`Qwen3Attention` ↔ `Attention` 的 KV 缓存交互**：`Qwen3Attention.forward` 将 Q/K/V 传入 `Attention.forward`，后者通过 `get_context()` 获取 `slot_mapping` 与 `block_tables`，完成 KV 写入与 FlashAttention 计算（[qwen3.py:L79-L96](nanovllm%2Fmodels%2Fnanovllm%2Fmodels%2Fqwen3.py#L79-L96&isFile=true)、[attention.py:L60-L77](nanovllm%2Fmodels%2Fnanovllm%2Fmodels%2Fqwen3.py#L79-L96&isFile=true)）。这是关键交互，因为它将模型层与 PagedAttention 引擎解耦——模型层不感知缓存细节，只传 K/V。

3. **`Qwen3ForCausalLM` ↔ `ParallelLMHead` 的 logits 汇总交互**：`compute_logits` 委托给 `ParallelLMHead.forward`，后者在 TP>1 时通过 `dist.gather` 汇总各卡 logits（[qwen3.py:L227-L232](nanovllm%2Fmodels%2Fnanovllm%2Fmodels%2Fqwen3.py#L227-L232&isFile=true)、[embed_head.py:L58-L68](nanovllm%2Fmodels%2Fnanovllm%2Fmodels%2Fqwen3.py#L227-L232&isFile=true)）。这是关键交互，因为它决定了最终输出分布的正确性。

4. **`Qwen3Attention` ↔ `RotaryEmbedding` 的位置编码交互**：`Qwen3Attention.forward` 在 QK-Norm 之后调用 `rotary_emb(positions, q, k)`，`RotaryEmbedding.forward` 通过 `cos_sin_cache[positions]` 索引批量位置（[qwen3.py:L92](nanovllm%2Fmodels%2Fnanovllm%2Fmodels%2Fqwen3.py#L92&isFile=true)、[rotary_embedding.py:L42-L53](nanovllm%2Fmodels%2Fnanovllm%2Fmodels%2Fqwen3.py#L92&isFile=true)）。这是关键交互，因为它支持变长 batch 中不同序列的独立位置。


### 3.4.7 核心实现与设计模式

#### 3.4.7.1 核心算法/逻辑详解

##### 3.4.7.1.1 张量并行线性层切分算法

**列切分（Column Parallel）**：将权重按输出维度（`tp_dim=0`）切分到各卡，每卡持有 `output_size / tp_size` 行。前向时各卡独立计算 `F.linear`，无需通信。权重加载时按 `tp_rank * shard_size` 偏移 `narrow`（[linear.py:L57-L62](nanovllm%2Fmodels%2Fnanovllm%2Flayers%2Flinear.py#L57-L62&isFile=true)）。

**行切分（Row Parallel）**：将权重按输入维度（`tp_dim=1`）切分，每卡持有 `input_size / tp_size` 列。前向时各卡独立计算部分和，最后 `all_reduce` 汇总（[linear.py:L140-L144](nanovllm%2Fmodels%2Fnanovllm%2Flayers%2Flinear.py#L140-L144&isFile=true)）。bias 只在 rank0 上加，避免重复。

**QKV 融合切分**：`QKVParallelLinear` 将 Q、K、V 三个投影合并为一个大矩阵，输出维度为 `(total_num_heads + 2 * total_num_kv_heads) * head_size`。权重加载时按 `loaded_shard_id` 定位偏移（[linear.py:L103-L118](nanovllm%2Fmodels%2Fnanovllm%2Flayers%2Flinear.py#L103-L118&isFile=true)）：

```
q: offset = 0,                          size = num_heads * head_size
k: offset = num_heads * head_size,      size = num_kv_heads * head_size
v: offset = num_heads * head_size + num_kv_heads * head_size, size = num_kv_heads * head_size
```

**Merged 切分**：`MergedColumnParallelLinear` 将多个同输入、不同输出的投影合并（如 gate/up），按 `loaded_shard_id` 定位偏移（[linear.py:L78-L84](nanovllm%2Fmodels%2Fnanovllm%2Flayers%2Flinear.py#L78-L84&isFile=true)）。

**复杂度**：权重加载为 O(1) 的 `narrow + copy`；前向为 O(batch × in × out / tp_size) 的矩阵乘。

##### 3.4.7.1.2 PagedAttention KV 缓存写入算法

`store_kvcache_kernel` 是一个 Triton kernel，每个 program 处理一个 token（[attention.py:L11-L31](nanovllm%2Fmodels%2Fnanovllm%2Flayers%2Fattention.py#L11-L31&isFile=true)）：

```
idx = program_id(0)                    # token 索引
slot = load(slot_mapping_ptr + idx)    # 目标缓存槽位
if slot == -1: return                  # padding token 跳过
key_offsets = idx * key_stride + arange(0, D)
value_offsets = idx * value_stride + arange(0, D)
key = load(key_ptr + key_offsets)
value = load(value_ptr + value_offsets)
cache_offsets = slot * D + arange(0, D)
store(k_cache_ptr + cache_offsets, key)
store(v_cache_ptr + cache_offsets, value)
```

**关键设计**：
- **散射写入**：`slot_mapping` 将逻辑 token 位置映射到物理缓存槽位，支持 PagedAttention 的非连续块分配。
- **早退优化**：`slot == -1` 时直接返回，避免 padding token 污染缓存。
- **stride 校验**：`store_kvcache` 中有 4 处 `assert` 确保 K/V 最后一维连续、head 维 stride 正确（[attention.py:L36-L39](nanovllm%2Fmodels%2Fnanovllm%2Flayers%2Fattention.py#L36-L39&isFile=true)）。

##### 3.4.7.1.3 分布式词嵌入算法

`VocabParallelEmbedding.forward`（[embed_head.py:L35-L43](nanovllm%2Fmodels%2Fnanovllm%2Flayers%2Fembed_head.py#L35-L43&isFile=true)）：

```
if tp_size > 1:
    mask = (x >= vocab_start_idx) & (x < vocab_end_idx)   # 本卡负责的 token
    x = mask * (x - vocab_start_idx)                       # 重映射到本地索引
y = F.embedding(x, self.weight)                            # 本地 embedding
if tp_size > 1:
    y = mask.unsqueeze(1) * y                              # 非本卡 token 置零
    dist.all_reduce(y)                                     # 汇总
return y
```

**关键设计**：通过 mask 将非本卡 token 的 embedding 置零，再 `all_reduce` 求和，等价于"每卡只贡献自己负责的 token 的 embedding"。这是 Megatron-LM 风格的词表并行。

##### 3.4.7.1.4 Gumbel-Max 采样算法

`Sampler.forward`（[sampler.py:L7-L11](nanovllm%2Fmodels%2Fnanovllm%2Flayers%2Fsampler.py#L7-L11&isFile=true)）：

```
logits = logits.float().div_(temperatures.unsqueeze(dim=1))   # 温度缩放
probs = torch.softmax(logits, dim=-1)                          # 概率分布
sample_tokens = probs.div_(torch.empty_like(probs).exponential_(1).clamp_min_(1e-10)).argmax(dim=-1)
```

**原理**：Gumbel-Max 技巧——对概率 `p_i` 除以独立指数分布随机变量 `E_i ~ Exp(1)`，取 argmax 等价于按 `p_i` 采样。`clamp_min_(1e-10)` 防止除零。

#### 3.4.7.2 设计模式应用分析

1. **模板方法模式（Template Method）**：`LinearBase` 定义 `forward` 抽象方法（[linear.py:L30-L31](nanovllm%2Fmodels%2Fnanovllm%2Flayers%2Flinear.py#L30-L31&isFile=true)），子类 `ReplicatedLinear`、`ColumnParallelLinear`、`RowParallelLinear` 各自实现。**优点**：统一接口，便于在模型中替换切分策略；**缺点**：Python 无强制抽象，需靠约定。

2. **工厂模式（Factory）**：`get_rope` 使用 `@lru_cache(1)` 缓存 `RotaryEmbedding` 实例（[rotary_embedding.py:L56-L63](nanovllm%2Fmodels%2Fnanovllm%2Flayers%2Frotary_embedding.py#L56-L63&isFile=true)），本质是单例工厂。**优点**：避免重复构造 cos/sin 缓存（大矩阵）；**缺点**：`lru_cache(1)` 只缓存一个实例，多模型场景会失效。

3. **策略模式（Strategy）**：`Attention.forward` 根据 `context.is_prefill` 与 `context.block_tables` 选择不同 FlashAttention 路径（[attention.py:L60-L77](nanovllm%2Fmodels%2Fnanovllm%2Flayers%2Fattention.py#L60-L77&isFile=true)），本质是运行时策略选择。**优点**：针对不同负载选择最优 kernel；**缺点**：分支逻辑与 `Context` 强耦合。

4. **组合模式（Composite）**：`Qwen3Model` 通过 `nn.ModuleList` 组合 N 个 `Qwen3DecoderLayer`（[qwen3.py:L180](nanovllm%2Fmodels%2Fnanovllm%2Fmodels%2Fqwen3.py#L180&isFile=true)），`Qwen3ForCausalLM` 组合 `Qwen3Model` 与 `ParallelLMHead`。**优点**：层次清晰，易于扩展层数；**缺点**：无。

5. **装饰器模式（Decorator）**：`@torch.compile` 装饰 `rms_forward`、`add_rms_forward`、`RotaryEmbedding.forward`、`SiluAndMul.forward`、`Sampler.forward`（[layernorm.py:L14](nanovllm%2Fmodels%2Fnanovllm%2Flayers%2Flayernorm.py#L14&isFile=true)、[rotary_embedding.py:L42](nanovllm%2Fmodels%2Fnanovllm%2Flayers%2Flayernorm.py#L14&isFile=true)、[activation.py:L8](nanovllm%2Fmodels%2Fnanovllm%2Flayers%2Flayernorm.py#L14&isFile=true)、[sampler.py:L7](nanovllm%2Fmodels%2Fnanovllm%2Flayers%2Flayernorm.py#L14&isFile=true)）。**优点**：零侵入获得图编译加速；**缺点**：首次调用有编译开销，动态形状可能触发重编译。

6. **权重加载器注入（Weight Loader Injection）**：`LinearBase.__init__` 将 `self.weight_loader` 绑定到 `self.weight.weight_loader`（[linear.py:L24](nanovllm%2Fmodels%2Fnanovllm%2Flayers%2Flinear.py#L24&isFile=true)），供外部加载器回调。**优点**：解耦权重加载逻辑与层定义；**缺点**：隐式契约，需外部加载器配合。


### 3.4.8 关键数据结构与模型

#### 3.4.8.1 `Qwen3Config`（外部依赖）

- **定义位置**：来自 `transformers` 库，非本模块定义。
- **字段说明**：`hidden_size`、`num_attention_heads`、`num_key_value_heads`、`max_position_embeddings`、`rms_norm_eps`、`intermediate_size`、`hidden_act`、`vocab_size`、`num_hidden_layers`、`tie_word_embeddings`、`attention_bias`、`head_dim`、`rope_theta`、`rope_scaling`。
- **核心作用**：作为 `Qwen3ForCausalLM` 构造参数，驱动所有子模块的维度配置。
- **数据流转**：由引擎侧从 HuggingFace 加载，传入 `Qwen3ForCausalLM.__init__`，再逐层传递给 `Qwen3Model`、`Qwen3DecoderLayer`、`Qwen3Attention`、`Qwen3MLP`。

#### 3.4.8.2 `Context`（外部依赖）

- **定义位置**：`nanovllm/utils/context.py`，非本模块定义。
- **字段说明**：`is_prefill`、`slot_mapping`、`block_tables`、`cu_seqlens_q`、`cu_seqlens_k`、`max_seqlen_q`、`max_seqlen_k`、`context_lens`。
- **核心作用**：作为全局上下文，在 `Attention.forward` 与 `ParallelLMHead.forward` 中通过 `get_context()` 获取，驱动 PagedAttention 与 logits 选择。
- **数据流转**：由引擎侧在每次前向之前设置，本模块只读。

#### 3.4.8.3 `packed_modules_mapping`（类属性）

- **定义位置**：[qwen3.py:L200-L206](nanovllm%2Fmodels%2Fnanovllm%2Fmodels%2Fqwen3.py#L200-L206&isFile=true)。
- **字段说明**：字典，将 HuggingFace 权重名（`q_proj`、`k_proj`、`v_proj`、`gate_proj`、`up_proj`）映射到本模块的融合权重名与 shard_id。
- **核心作用**：供外部权重加载器识别"哪些 HF 权重需要合并到本模块的哪个融合层"。
- **数据流转**：类属性，加载时被外部加载器读取，不参与前向。

#### 3.4.8.4 `cos_sin_cache`（RoPE 缓存）

- **定义位置**：[rotary_embedding.py:L38](nanovllm%2Fmodels%2Fnanovllm%2Flayers%2Frotary_embedding.py#L38&isFile=true)。
- **字段说明**：`Tensor`，形状 `[max_position, 1, rotary_dim]`，前一半为 cos，后一半为 sin。
- **核心作用**：预计算所有位置的 cos/sin，前向时按 `positions` 索引，避免重复计算。
- **数据流转**：构造时创建，`register_buffer(persistent=False)` 注册为非持久化 buffer，不参与 state_dict 保存；前向时只读。

#### 3.4.8.5 `k_cache` / `v_cache`（KV 缓存）

- **定义位置**：[attention.py:L57](nanovllm%2Fmodels%2Fnanovllm%2Flayers%2Fattention.py#L57&isFile=true)。
- **字段说明**：`Tensor`，初始为空 `torch.tensor([])`，由引擎侧在分配缓存后注入。
- **核心作用**：存储 PagedAttention 的 K/V 缓存块，供 decode 阶段读取。
- **数据流转**：构造时为空；引擎侧分配后注入；`store_kvcache` 写入；`flash_attn_with_kvcache` 读取。

#### 3.4.8.6 `weight_loader`（权重加载回调）

- **定义位置**：[linear.py:L24](nanovllm%2Fmodels%2Fnanovllm%2Flayers%2Flinear.py#L24&isFile=true)、[embed_head.py:L26](nanovllm%2Fmodels%2Fnanovllm%2Flayers%2Flinear.py#L24&isFile=true)。
- **字段说明**：绑定到 `Parameter` 上的方法，签名因层类型而异（`(param, loaded_weight)` 或 `(param, loaded_weight, shard_id)`）。
- **核心作用**：供外部权重加载器回调，实现按 TP 切分的权重加载。
- **数据流转**：构造时绑定；加载时被外部调用；不参与前向。


### 3.4.9 错误处理与健壮性

#### 3.4.9.1 错误处理策略

本模块采用 **assert 断言 + 早退** 的轻量级错误处理策略，未定义自定义异常类：

- **形状/维度校验**：`Qwen3Attention.__init__` 中 `assert self.total_num_heads % tp_size == 0`（[qwen3.py:L36](nanovllm%2Fmodels%2Fnanovllm%2Fmodels%2Fqwen3.py#L36&isFile=true)）、`assert self.total_num_kv_heads % tp_size == 0`（[qwen3.py:L39](nanovllm%2Fmodels%2Fnanovllm%2Fmodels%2Fqwen3.py#L36&isFile=true)），确保 head 数可被 TP 整除。
- **激活函数校验**：`Qwen3MLP.__init__` 中 `assert hidden_act == "silu"`（[qwen3.py:L117](nanovllm%2Fmodels%2Fnanovllm%2Fmodels%2Fqwen3.py#L117&isFile=true)），只支持 SiLU。
- **stride 校验**：`store_kvcache` 中 4 处 `assert` 校验 K/V 与缓存的 stride 连续性（[attention.py:L36-L39](nanovllm%2Fmodels%2Fnanovllm%2Flayers%2Fattention.py#L36-L39&isFile=true)）。
- **词表整除校验**：`VocabParallelEmbedding.__init__` 中 `assert num_embeddings % tp_size == 0`（[embed_head.py:L20](nanovllm%2Fmodels%2Fnanovllm%2Flayers%2Fembed_head.py#L20&isFile=true)）。
- **RoPE 维度校验**：`RotaryEmbedding.__init__` 中 `assert rotary_dim == head_size`（[rotary_embedding.py:L30](nanovllm%2Fmodels%2Fnanovllm%2Flayers%2Frotary_embedding.py#L30&isFile=true)）。
- **早退**：`store_kvcache_kernel` 中 `if slot == -1: return`（[attention.py:L24](nanovllm%2Fmodels%2Fnanovllm%2Flayers%2Fattention.py#L24&isFile=true)），跳过 padding token。
- **除零保护**：`Sampler.forward` 中 `clamp_min_(1e-10)`（[sampler.py:L10](nanovllm%2Fmodels%2Fnanovllm%2Flayers%2Fsampler.py#L10&isFile=true)）。

**评价**：断言在开发期能快速暴露配置错误，但在生产环境（`python -O`）会被禁用，建议关键校验改为显式异常。

#### 3.4.9.2 日志记录 (Logging)

根据代码分析，**本模块未使用任何日志记录**（无 `logging`、`print` 或 `warnings` 调用）。所有错误均通过 `assert` 抛出 `AssertionError`。这是推理引擎核心计算层的常见做法——日志由上层引擎负责，计算层保持零开销。

#### 3.4.9.3 边界条件与校验 (Boundary Conditions & Validation)

- **TP 整除性**：所有并行层在构造时校验维度可被 `tp_size` 整除（[linear.py:L7-L9](nanovllm%2Fmodels%2Fnanovllm%2Flayers%2Flinear.py#L7-L9&isFile=true) 的 `divide` 函数）。
- **`residual is None` 分支**：`Qwen3DecoderLayer.forward` 首层 `residual=None` 时走 `rms_forward`，后续层走 `add_rms_forward`（[qwen3.py:L162-L165](nanovllm%2Fmodels%2Fnanovllm%2Fmodels%2Fqwen3.py#L162-L165&isFile=true)）。
- **`block_tables is None` 分支**：`Attention.forward` 在 prefill 且无 prefix cache 时直接使用传入的 K/V（[attention.py:L66-L67](nanovllm%2Fmodels%2Fnanovllm%2Flayers%2Fattention.py#L66-L67&isFile=true)）。
- **`k_cache.numel()` 为 0**：首次前向或未分配缓存时跳过 `store_kvcache`（[attention.py:L63](nanovllm%2Fmodels%2Fnanovllm%2Flayers%2Fattention.py#L63&isFile=true)）。
- **`tie_word_embeddings`**：为 True 时共享 `embed_tokens.weight` 与 `lm_head.weight`（[qwen3.py:L216-L217](nanovllm%2Fmodels%2Fnanovllm%2Fmodels%2Fqwen3.py#L216-L217&isFile=true)）。
- **`qkv_bias` 分支**：为 False 时启用 QK-Norm（[qwen3.py:L73-L75](nanovllm%2Fmodels%2Fnanovllm%2Fmodels%2Fqwen3.py#L73-L75&isFile=true)），为 True 时跳过。


### 3.4.10 依赖关系分析

#### 3.4.10.1 内部依赖

- **`models/qwen3.py`** 依赖 `layers/` 下的 6 个模块：`activation`、`attention`、`layernorm`、`linear`、`rotary_embedding`、`embed_head`。这是"模型组装层 → 算子层"的单向依赖。
- **`layers/attention.py`** 依赖 `nanovllm/utils/context.py` 的 `get_context()`，是算子层与引擎上下文层的唯一耦合点。
- **`layers/embed_head.py`** 同样依赖 `get_context()`，用于 prefill 时选择末位 token。
- **`layers/` 内部无循环依赖**：`linear.py`、`layernorm.py`、`activation.py`、`rotary_embedding.py`、`sampler.py` 相互独立；`attention.py` 与 `embed_head.py` 依赖 `context`，但不依赖其他 `layers/` 文件。

#### 3.4.10.2 外部依赖

**标准库**：
- `functools.lru_cache`：用于 `get_rope` 的单例缓存（[rotary_embedding.py:L1](nanovllm%2Fmodels%2Fnanovllm%2Flayers%2Frotary_embedding.py#L1&isFile=true)）。

**第三方框架/库**：
- **`torch` / `torch.nn` / `torch.nn.functional`**：所有张量计算与模块基类的基础。
- **`torch.distributed`**：张量并行的 `all_reduce`、`gather`、`get_rank`、`get_world_size`。
- **`transformers.Qwen3Config`**：HuggingFace 配置类，提供模型超参数。
- **`flash_attn`**：`flash_attn_varlen_func`（prefill）与 `flash_attn_with_kvcache`（decode），是本模块性能的核心来源。
- **`triton` / `triton.language`**：用于编写 `store_kvcache_kernel`，实现高效的 KV 散射写入。

**公司内部其他模块**：
- **`nanovllm.utils.context`**：提供 `get_context()`，返回全局 `Context` 对象，驱动 PagedAttention 与 logits 选择。

**关键第三方库影响分析**：

- **`flash_attn`**：决定了注意力的性能上限。`flash_attn_varlen_func` 支持变长序列打包，避免 padding 浪费；`flash_attn_with_kvcache` 直接支持 PagedAttention 的 `block_table`，是本模块能高效支持 PagedAttention 的关键。若 `flash_attn` 不可用，需回退到 PyTorch 原生 attention，性能将大幅下降。
- **`triton`**：`store_kvcache_kernel` 用 Triton 编写，避免了 PyTorch 高级索引的额外 kernel launch 与中间张量分配。Triton 的 JIT 编译在首次调用时有开销，但后续调用接近手写 CUDA 性能。
- **`torch.compile`**：对 `RMSNorm`、`RoPE`、`SiluAndMul`、`Sampler` 进行图编译，可融合多个小算子。但动态形状（如变长 batch）可能触发重编译，需配合 `dynamic=True` 或固定形状使用。


**文档结束**


# 4. 接口设计

## 4.1 总体设计

nano-vllm 是一个 **Python 库形态的推理引擎**，不对外暴露 HTTP/REST 或 GraphQL 接口，其接口策略如下：

- **接口风格**：以 **Python SDK（类与方法调用）** 为主。用户通过 `LLM(model_path, **kwargs)` 创建引擎实例，再调用 `generate(prompts, sampling_params)` 完成批量生成。内部张量并行场景下，`ModelRunner.call` 通过 `multiprocessing` + `SharedMemory` 实现**主从式 RPC**，但这是引擎内部机制，不对外暴露。
- **版本管理策略**：**无版本管理**。项目为研究型轻量实现，未定义 API 版本号或兼容性策略，接口演进依赖代码级变更。
- **认证与授权机制**：**无**。作为本地运行的 Python 库，不涉及网络认证；模型访问权限由文件系统权限与 HuggingFace 模型目录的访问控制决定。
- **错误响应统一格式**：**未定义统一错误格式**。模块文档明确指出"未定义自定义异常，依赖 Python 内置 `AssertionError`、`RuntimeError` 等"，采用 **assert 断言 + 早退** 的轻量级错误处理策略。典型断言包括：`Config.__post_init__` 校验模型路径存在与参数范围、`SamplingParams.__post_init__` 禁止贪心采样、`BlockManager._allocate_block` 校验引用计数、`Scheduler.schedule` 保证至少调度一个序列。生产环境建议替换为显式异常类并增加 `logging` 记录关键事件（如抢占、OOM、CUDA Graph 捕获失败）。

由于本项目为纯内部库形态，无网络接口，以下 4.2 节以 SDK 方法/类入口的形式汇总核心接口。

## 4.2 接口清单

| 方法 | 路径 / 命令 / 入口 | 功能描述 | 认证 | 优先级 |
|------|-------------------|----------|------|--------|
| METHOD | `LLM(model: str, **kwargs)` | 创建推理引擎实例，透传参数给 `Config` | 无 | 高 |
| METHOD | `LLMEngine.generate(prompts, sampling_params, use_tqdm=True)` | 批量生成主入口，返回 `[{"text", "token_ids"}]` | 无 | 高 |
| METHOD | `LLMEngine.add_request(prompt, sampling_params)` | 添加单个请求到调度队列，支持流式调用 | 无 | 高 |
| METHOD | `LLMEngine.step()` | 执行一次调度+推理+后处理，返回已完成序列输出 | 无 | 高 |
| METHOD | `LLMEngine.is_finished()` | 判断是否所有请求完成 | 无 | 中 |
| METHOD | `LLMEngine.exit()` | 关闭子进程、释放资源 | 无 | 中 |
| METHOD | `SamplingParams(temperature=1.0, max_tokens=64, ignore_eos=False)` | 构造采样参数，断言禁止贪心采样 | 无 | 高 |
| METHOD | `Config(model, max_num_batched_tokens=16384, ...)` | 构造全局配置，自动读取 `max_position_embeddings` 并校验 | 无 | 高 |
| METHOD | `Qwen3ForCausalLM.forward(input_ids, positions)` | 执行完整前向，返回 `hidden_states` | 内部 | 高 |
| METHOD | `Qwen3ForCausalLM.compute_logits(hidden_states)` | 通过 LM Head 计算 logits（Prefill 只算末位） | 内部 | 高 |
| METHOD | `Attention.forward(q, k, v)` | KV 写入 + FlashAttention 双路径计算 | 内部 | 高 |
| METHOD | `Sampler.forward(logits, temperatures)` | 基于 Gumbel-Max 的随机采样 | 内部 | 中 |
| METHOD | `ModelRunner.call(method_name, *args)` | 统一 RPC 调用入口，TP>1 时广播到其他 rank | 内部 | 中 |
| METHOD | `BlockManager.can_allocate(seq)` / `allocate(seq, n)` | 检查并执行 KV Cache 块分配 | 内部 | 中 |
| METHOD | `Scheduler.schedule()` | 执行一次 Prefill/Decode 调度决策 | 内部 | 中 |

# 5. 数据模型

## 5.1 设计目标

nano-vllm **不涉及任何持久化存储**（无数据库、无 ORM、无文件持久化），所有状态均为**内存对象**，生命周期与进程一致。这一设计选择的依据是：推理引擎的核心诉求是"低延迟、高吞吐"，任何持久化 I/O 都会引入不可控的延迟抖动；同时，请求的 KV Cache 与序列状态本质上是"会话级"数据，请求完成后即可丢弃，无需落盘。

在存储介质上，系统分为两类：**CPU 内存**承载 `Sequence`、`Block`、`Config`、`SamplingParams` 等控制面对象，以及 `BlockManager` 的块池与前缀哈希表；**GPU 显存**承载模型权重、KV Cache 张量（`k_cache`/`v_cache`）与 CUDA Graph 的显存池。模型权重从 safetensors 文件一次性加载到显存，之后只读。

一致性要求方面，系统采用**强一致**语义：`BlockManager` 通过引用计数（`ref_count`）保证多序列共享块时不会提前回收；`Scheduler` 的调度决策与 `ModelRunner` 的执行严格串行，不存在并发读写冲突。关键性能约束是：**KV Cache 显存必须按剩余显存动态计算**（`allocate_kv_cache` 基于 `torch.cuda.mem_get_info` 与 `memory_stats` 的 `peak`/`current` 修正），以避免 OOM；**前缀哈希必须跨进程一致**（使用 `xxhash.xxh64` 而非 Python 内置 `hash`，后者因随机化种子无法跨进程复用）。

## 5.2 模型实现

系统核心数据结构如下（均为内存对象，无数据库表）：

**`Sequence`（请求序列载体）**：贯穿调度、执行、后处理全流程。关键字段包括 `seq_id`（全局自增 ID）、`status`（`WAITING`/`RUNNING`/`FINISHED` 枚举）、`token_ids`（完整 token 序列）、`last_token`（Decode 输入）、`num_tokens`/`num_prompt_tokens`/`num_cached_tokens`/`num_scheduled_tokens`（各类计数）、`is_prefill`（阶段标志）、`block_table`（KV Cache 块 ID 列表）、`temperature`/`max_tokens`/`ignore_eos`（采样参数快照）。通过 `__getstate__`/`__setstate__` 实现跨进程序列化优化：Prefill 阶段序列化完整 `token_ids`，Decode 阶段仅序列化 `last_token`。

**`Block`（KV Cache 最小分配单元）**：字段包括 `block_id`、`ref_count`（引用计数，多序列共享时 > 1）、`hash`（前缀哈希，-1 表示未计算）、`token_ids`（块内 token，用于哈希碰撞校验）。生命周期为：`BlockManager.__init__` 创建 → `_allocate_block` 重置 → `hash_blocks` 更新哈希 → `deallocate` 递减引用计数 → 归零后回收到 `free_block_ids`。

**`BlockManager`（块池与前缀哈希表）**：维护 `blocks: list[Block]`、`hash_to_block_id: dict[int,int]`（前缀哈希到块 ID 的映射）、`free_block_ids: deque[int]`、`used_block_ids: set[int]`。核心算法 `compute_hash` 使用链式 xxhash：将前一块的哈希作为本块前缀输入，保证语义正确性；`can_allocate` 中额外校验 `blocks[block_id].token_ids != token_ids` 防止哈希碰撞导致错误复用。

**`Context`（全局推理上下文单例）**：字段包括 `is_prefill`、`cu_seqlens_q/k`（FlashAttention varlen 累积序列长度）、`max_seqlen_q/k`、`slot_mapping`（token 到 KV Cache 槽位映射）、`context_lens`（Decode 上下文长度）、`block_tables`（PagedAttention 块表）。由 `ModelRunner.prepare_prefill`/`prepare_decode` 通过 `set_context` 写入，模型层通过 `get_context` 读取，`run` 末尾 `reset_context` 清空。

**`Config`（全局配置中心）**：字段包括 `model`、`max_num_batched_tokens`、`max_num_seqs`、`max_model_len`、`gpu_memory_utilization`、`tensor_parallel_size`、`enforce_eager`、`kvcache_block_size`、`num_kvcache_blocks`（初始 -1，由 `allocate_kv_cache` 动态填充）、`hf_config`、`eos`。`__post_init__` 中校验模型路径存在、`kvcache_block_size % 256 == 0`、`1 <= tensor_parallel_size <= 8`，并将 `max_model_len` 裁剪为 `min(max_model_len, hf_config.max_position_embeddings)`。

**`SamplingParams`（采样参数）**：字段包括 `temperature`、`max_tokens`、`ignore_eos`，`__post_init__` 断言 `temperature > 1e-10` 禁止贪心采样。

**`Qwen3Config`（外部依赖）**：来自 `transformers` 库，提供 `hidden_size`、`num_attention_heads`、`num_key_value_heads`、`max_position_embeddings`、`rms_norm_eps`、`intermediate_size`、`hidden_act`、`vocab_size`、`num_hidden_layers`、`tie_word_embeddings`、`attention_bias`、`head_dim`、`rope_theta`、`rope_scaling` 等超参数，驱动所有子模块的维度配置。

**`cos_sin_cache`（RoPE 缓存）**：形状 `[max_position, 1, rotary_dim]`，前一半为 cos、后一半为 sin，通过 `register_buffer(persistent=False)` 注册为非持久化 buffer，不参与 `state_dict` 保存，前向时按 `positions` 索引。

**`k_cache` / `v_cache`（KV Cache 张量）**：初始为空 `torch.tensor([])`，由引擎侧在 `allocate_kv_cache` 后注入，布局为 `torch.empty(2, num_layers, num_blocks, block_size, num_kv_heads, head_dim)`，第 0 维区分 K/V，便于按层切片赋值给各 Attention 模块。

**`packed_modules_mapping`（类属性）**：字典，将 HuggingFace 权重名（`q_proj`、`k_proj`、`v_proj`、`gate_proj`、`up_proj`）映射到本模块的融合权重名与 `shard_id`，供外部权重加载器识别"哪些 HF 权重需要合并到哪个融合层"，不参与前向。