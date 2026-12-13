# nano-vLLM 学习计划

试着用一条真实请求讲清楚：prompt 怎样进入引擎，每轮处理哪些 token，KV cache 如何复用，以及生成结果何时返回

## 跑通一次生成

- [x] 打开 [example.py](../example.py)，确认本地模型路径，找到 prompt、采样参数和调用 `generate()` 的位置。
- [x] 在已配好的环境中运行示例，只保留一条短 prompt，记录实际送入模型的文本和返回结果。
- [x] 固定 prompt，分别用 `max_tokens=1` 和 `max_tokens=16` 运行。查看结果里的 `token_ids`，数一数两次实际生成了几个 token。
- [x] **自测**　指出哪部分是输入、哪部分是新生成的内容，并说明为什么输出可能短于 `max_tokens`。

## 读懂引擎主循环

- [x] 从 [LLM](../nanovllm/llm.py) 跳到 [LLMEngine](../nanovllm/engine/llm_engine.py)，找到示例实际调用的 `generate()`。
- [x] 顺着 `add_request()` 阅读一条文本如何被编码、包装成 `Sequence`、加入调度器。记下这三步各由谁负责。
- [x] 展开一次 `step()`，画出 `schedule → 模型执行 → postprocess`，在每个箭头旁写下传递的数据。可对照已有的 [引擎流程图](LLMEngine.excalidraw)。
- [x] **自测**　从 `generate()` 指出控制下一轮执行的循环条件，以及完成的请求在哪里被解码为文本。

## 跟踪一个请求的前两轮

- [x] 读 [Sequence](../nanovllm/engine/sequence.py)，找到提示词长度、已生成 token 数、最后一个 token 和 `append_token()`。
- [x] 选一条短 prompt，设 `max_tokens=2, ignore_eos=True`。在 `step()` 和 `postprocess()` 观察第一轮，记下阶段、输入 token 数和采样得到的 ID。
- [x] 按同样方式记录第二轮，整理成两行表格。核对第一轮采样出的 ID 与第二轮送进模型的 ID。
- [x] **自测**　用表中的数字解释 prefill 和 decode 的区别，并指出第一个输出 token 来自哪一轮。

## 看懂 KV cache 的分块管理

- [x] 对照 [Sequence](../nanovllm/engine/sequence.py) 和 [BlockManager](../nanovllm/engine/block_manager.py)，找到序列的 `block_table`、**物理块编号**和**引用计数**。
- [x] 纸上假设每块容纳 4 个 token，画出存放 4 个和 5 个 token 的两种布局。标出第 5 个 token 对应的逻辑块和块内位置。
- [x] 对照 `allocate()`、`may_append()` 和 `deallocate()`，标出何时分配、追加和释放块。再追踪一次两个请求共享完整前缀块时的引用计数。
- [x] **自测**　用图解释 decode 为什么能复用前文的 key 和 value，以及一个请求结束后，共享块何时可以重新分配。

## 观察两个请求怎样组成 batch

- [x] 读 [Scheduler](../nanovllm/engine/scheduler.py)，找到等待队列、运行队列，以及 `schedule()` 返回的序列列表和阶段标志。
- [x] 在同一次 `generate()` 中传入两条短 prompt，分别设置生成上限为 1 和 4，并设置 `ignore_eos=True`，让两条请求在不同轮次结束。
- [x] 在调度后和 `postprocess()` 后观察状态。每轮记下阶段、被选中的请求 ID、各自已生成的 token 数，以及仍在运行的请求。
- [x] **自测**　圈出短请求最后一次出现的 batch，指出它在哪里被移出运行队列、在哪里归还缓存块。

## 从调度结果跟到 GPU 执行

- [ ] 打开 [ModelRunner](../nanovllm/engine/model_runner.py)，从 `run()` 找到准备输入、模型前向和采样的调用顺序。
- [ ] 沿用第 3 天的请求，对照 `prepare_prefill()` 和 `prepare_decode()`，各记录一次 `input_ids` 和 `positions` 的值或形状。
- [ ] 沿 `run_model()` 找到 logits 的计算，再看 [Sampler](../nanovllm/layers/sampler.py) 如何选出 token ID。回到调度器，找到这个 ID 被追加到序列的位置。
- [ ] **自测**　挑第二轮的一个 token，指出它的输入 ID、位置、采样结果分别在哪里能看到。

## 独立复盘

- [ ] 合上源码，重画两个请求的全过程，覆盖入队、prefill、decode、短请求结束和长请求继续生成。
- [ ] 打开源码，在图上标出每个环节的文件和函数，把记错的调用顺序或状态变化改正。
- [ ] 把短请求的生成上限从 1 改为 2。运行前预测哪一轮的 batch 会变化，再用第 5 天的记录方法核对。
- [ ] **自测**　用 5 分钟看图讲完整条链，再用 15 分钟回查讲得最含糊的一处，补上一组实际 token ID、队列状态或块表作为例子。
