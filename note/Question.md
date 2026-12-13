**Q: **什么时候会进入`nanovllm/engine/scheduler.py:line 65`的分支？按理来说能进到while内部的一定是在running的seq啊，为啥要再check一遍是否是running

*A：*如果RUNNING队列在弹出这条后没有可以用于释放的请求就直接把这条请求本身preempt了

---
**Q: **接上一个问题：被 `preempt` 的请求会回到 `waiting` 队首。下一轮调度会立刻恢复它，让原来在 `running` 里的请求暂停 decode 吗？

*A：*队首请求会先被检查。原来的请求这一轮能否继续 decode，取决于调度器能否为队首请求分配恢复 prefill 所需的 KV block（即这一轮触发preempt的step结束后有seq完成，足够的block被释放了）

- 如果分配成功，调度器会把这条请求加入 `scheduled_seqs`，并在 prefill 调度结束后执行 `return scheduled_seqs, True`。本轮只运行 prefill，原有请求留在 `running`，保留已分配的 KV block。如果恢复需要分多轮 prefill，decode 也可能推迟多轮。
- 如果 `can_allocate(seq) == -1`，`break` 只退出 prefill 循环。由于检查的是本轮第一条请求，`scheduled_seqs` 仍为空，调度器会跳过上述 `return`，继续执行下面的 decode 调度。被抢占的请求留在 `waiting` 队首，下一轮再检查。

例如，A 在 decode 时需要一个新 block，于是调度器抢占队尾的 B，把腾出的 block 分给 A。如果 A 生成一个 token 后仍在运行，且剩余空间不足以恢复 B，下一轮就会先检查 B，再调度 A。如果 A 恰好在这一步结束，释放后空间足够恢复 B，下一轮就会选中 B 做 prefill。

---
**Q：**为啥`scheduler.py:line33`这里是`remaining==0`而不是<=0（`remaining = self.max_num_batched_tokens - num_batched_tokens`）？

*A：*line47的`min(num_tokens, remaining)`和line48的`num_batched_tokens += seq.num_scheduled_tokens`保证了batched_token不超过max_num_batched_token，这个scheduler是对seq而言的，这个循环就是在**组batch**，btw最后一个被`min(num_tokens, remaining)`的WAITING请求就会进入chunked prefill

---
**Q：**`BlockSize`大小的设置对于整个推理有什么影响呢，比如decode中如果没有打满一个block的kv会被复用吗？

*A：*`BlockSize`直观的影响就是碎片化程度，如果block太小，可能会导致频繁的preempt和恢复，增加调度开销；如果block太大，可能会浪费内存资源，尤其是在处理短序列时；而decode中如果没有打满一个块时，没有被纳入Block的kVCache是可以被请求内复用的（但是请求外就无法服用了），因为KVCache在forward过程中写入显存了，block仅仅是在CPU端登记元数据来标注GPU中对应的缓存块