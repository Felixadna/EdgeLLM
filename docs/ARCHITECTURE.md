# 执行与所有权

```text
HF config + safetensors -> convert.py -> EDGEQ301 -> Model
HF tokenizer.json       -> vocab.py   -> EDGEBPE1 -> Tokenizer
CLI / worker -> Engine::run -> metadata upload -> forward or graph -> logits
                  Request -> PagePool::Lease -> shared physical K/V buffers
```

- GPU 持有 driver context、非默认 stream、NVRTC 模块和绑定该流的 cuBLAS handle。Buffer 独占分配，移动后原指针清零。Tensor 持有存储，TensorView 描述矩阵及分组 scale。模型按 8 MiB 分块传输，不把整个文件读进普通堆内存。
- 每层 11 个张量。投影宽度由 heads × head_dim 和 kv_heads × head_dim 分别计算。0.6B 的隐藏宽度 1024，查询宽度 2048。4B 分别为 2560 和 4096。两个模型的 head_dim 都是 128。词表输出复用共享嵌入。
- 同一请求连续 M 个 token 可以作为一个块前向，每层先写全部 KV，再由各行的逻辑位置限制可见范围。只对最后一行做输出投影。多个请求的解码各占一行，各自使用独立页表。混合长度请求共享固定工作区，单个调用完成同步之后返回。
- 单线程所有权顺序为 GPU、Model、Engine、Request，按相反顺序销毁。不要跨线程并发操作同一上下文。调用者负责在上限内调度。每个 Engine 复用固定地址工作区和不同批大小的图。模型外的采样和解码在主机上执行，完整 logits 的回传是已知成本。
- 词表导出以真实 merge rank 存储 token 对。运行时执行 NFC、PCRE2 分词、字节映射和逐对合并。支持两个指定版本的非思考聊天模板。交互模式重新编码全部历史。超长 BPE 片段被拒绝。
- HTTP 由 Python 标准库绑定回环地址，使用 tokenizers 编码。调度器将请求放入最多 64 项等待队列，单个 C++ 子进程加载模型，按轮接纳和回收请求。新请求 Prefill 串行，解码动态合批。流式连接写失败时通知取消。当前没有远端鉴权、持久化、工具调用或非流式请求主动中断 API。

## 执行路径图

```mermaid
flowchart TD
    source["HF config + shards"] --> conv["Offline converter"]
    conv --> weights["Model · GPU weights"]
    vocab["Tokenizer export"] --> cli["C++ CLI · BPE and sampling"]
    http["Local HTTP and SSE"] --> queue["Python queue and tokenizer"]
    queue --> worker["C++ worker"]
    cli --> run["Engine::run"]
    worker --> run
    run --> meta["IDs, positions, page tables"]
    pool["PagePool · reference counts and COW"] --> meta
    meta --> route{"Schedule"}
    route --> pre["Chunked prefill · one request"]
    route --> dec["Batched decode · eager or graph"]
    pre --> layer["Transformer layers"]
    dec --> layer
    weights --> layer
    layer --> proj["Dense cuBLAS or W4 projections"]
    proj --> att["Q/K Norm, RoPE, KV write, GQA"]
    att --> mem["Physical K/V pages"]
    mem --> att
    att --> ff["Residual, RMSNorm, SwiGLU, down"]
    ff --> head["Final Norm and shared LM head"]
    head --> logits["Host logits, next token"]
    logits --> cli
    logits --> worker
```

投影节点表示多处调用的同一分派机制。单层确切顺序以 [Engine::forward](../include/edge/model.hpp) 为准。
