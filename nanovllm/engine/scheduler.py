from collections import deque # collection是py标准库，提供一个双端队列double-ended queue (deque)

from nanovllm.config import Config
from nanovllm.engine.sequence import Sequence, SequenceStatus
from nanovllm.engine.block_manager import BlockManager


class Scheduler:

    def __init__(self, config: Config):
        self.max_num_seqs = config.max_num_seqs
        self.max_num_batched_tokens = config.max_num_batched_tokens
        self.eos = config.eos
        self.block_size = config.kvcache_block_size
        self.block_manager = BlockManager(config.num_kvcache_blocks, config.kvcache_block_size)
        self.waiting: deque[Sequence] = deque() # waiting和running都是队列
        self.running: deque[Sequence] = deque()

    def is_finished(self):
        return not self.waiting and not self.running

    def add(self, seq: Sequence):
        self.waiting.append(seq) # 队列右边加入这个seq

    def schedule(self) -> tuple[list[Sequence], bool]:
        scheduled_seqs = []
        num_batched_tokens = 0

        # prefill优先
        while self.waiting and len(scheduled_seqs) < self.max_num_seqs: # 这里就是条数的约束点
            seq = self.waiting[0]
            remaining = self.max_num_batched_tokens - num_batched_tokens
            if remaining == 0: # 为啥这是==0
                break
            if not seq.block_table:
                # 在prefill的时候，针对某个请求，如果block_table为空，则要预先分配block
                num_cached_blocks = self.block_manager.can_allocate(seq)
                if num_cached_blocks == -1:
                    break
                num_tokens = seq.num_tokens - num_cached_blocks * self.block_size # 其实这里应该是num_new_token
            else:
                num_tokens = seq.num_tokens - seq.num_cached_tokens
            if remaining < num_tokens and scheduled_seqs:  # only allow chunked prefill for the first seq
                break
            if not seq.block_table:
                self.block_manager.allocate(seq, num_cached_blocks)
            seq.num_scheduled_tokens = min(num_tokens, remaining) # 这里保证了line33不可能小于0，最多就是等于
            num_batched_tokens += seq.num_scheduled_tokens
            if seq.num_cached_tokens + seq.num_scheduled_tokens == seq.num_tokens:
                seq.status = SequenceStatus.RUNNING
                self.waiting.popleft()
                self.running.append(seq)
            scheduled_seqs.append(seq)

        if scheduled_seqs:
            return scheduled_seqs, True

        # decode
        while self.running and len(scheduled_seqs) < self.max_num_seqs:
            seq = self.running.popleft() # max_num_seqs的约束下，取出running队列左侧的全部seq进入这一轮的decode
            while not self.block_manager.can_append(seq):
                # 这个can_append很有意思，只有free_block不够的时候会返回false，进入这个分支触发preempt
                if self.running:
                    self.preempt(self.running.pop()) # 从右侧preempt一个（最晚进入running的那个seq）
                else:
                    # pop出当前decode请求之后，running队列为空了，说明没有其他seq可以preempt了，这个seq就只能被preempt了
                    self.preempt(seq)
                    break
            else: # 如果can_append返回true，则进入这个分支
                seq.num_scheduled_tokens = 1 # 对这个seq来说，decode就是schedule一个token，符合decode的定义
                seq.is_prefill = False
                self.block_manager.may_append(seq) # 直接append一个
                scheduled_seqs.append(seq)
        assert scheduled_seqs
        # reversed()为了抵消反转，保持左右顺序与最开头popleft前的顺序一致！
        self.running.extendleft(reversed(scheduled_seqs)) 
        return scheduled_seqs, False

    def preempt(self, seq: Sequence):
        """
        直接整条弹出，然后记录为prefill，也就是preempt机制的实现
        """
        seq.status = SequenceStatus.WAITING
        seq.is_prefill = True
        self.block_manager.deallocate(seq)
        self.waiting.appendleft(seq)

    def postprocess(self, seqs: list[Sequence], token_ids: list[int], is_prefill: bool):
        for seq, token_id in zip(seqs, token_ids):
            self.block_manager.hash_blocks(seq) # 看看是否写满blk，写满256要注册进blk tlb中
            seq.num_cached_tokens += seq.num_scheduled_tokens # 对每条请求而言将该轮完成的token标记为cached，用于复用
            seq.num_scheduled_tokens = 0
            if is_prefill and seq.num_cached_tokens < seq.num_tokens:
                continue # 用于处理chunked prefill，即已cached（已处理）的token还没达到总token数，继续prefill，一般用于prefill批的最后一条被截断请求
            seq.append_token(token_id)
            if (not seq.ignore_eos and token_id == self.eos) or seq.num_completion_tokens == seq.max_tokens:
                # 触发条件：未设置ignore.eos且token_id==eos，或者num_completion_tokens==max_tokens（如果max_tokens=1则会在prefill后立刻触发结束）
                seq.status = SequenceStatus.FINISHED
                self.block_manager.deallocate(seq) # 依次从尾部释放所有块
                self.running.remove(seq) # 将该seq彻底移出队列
