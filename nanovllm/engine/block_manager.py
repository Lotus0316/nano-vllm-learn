from collections import deque
import xxhash
import numpy as np

from nanovllm.engine.sequence import Sequence


class Block:

    def __init__(self, block_id):
        self.block_id = block_id
        self.ref_count = 0 # 该Block的引用次数
        self.hash = -1
        self.token_ids = []

    def update(self, hash: int, token_ids: list[int]):
        self.hash = hash
        self.token_ids = token_ids

    def reset(self):
        self.ref_count = 1
        self.hash = -1
        self.token_ids = []


class BlockManager:

    def __init__(self, num_blocks: int, block_size: int):
        self.block_size = block_size
        self.blocks: list[Block] = [Block(i) for i in range(num_blocks)]
        self.hash_to_block_id: dict[int, int] = dict()
        self.free_block_ids: deque[int] = deque(range(num_blocks)) # 注意这里free_block_ids是一个队列
        self.used_block_ids: set[int] = set() # 而used_block_id只是set

    @classmethod # 普通方法第一个参数是self，类方法第一个参数是cls，访问类本身
    def compute_hash(cls, token_ids: list[int], prefix: int = -1):
        h = xxhash.xxh64()
        if prefix != -1:
            h.update(prefix.to_bytes(8, "little"))
        h.update(np.array(token_ids).tobytes())
        return h.intdigest()

    def _allocate_block(self) -> int:
        block_id = self.free_block_ids.popleft() # 从左弹出一个分配给当前序列
        block = self.blocks[block_id]
        assert block.ref_count == 0
        if block.hash != -1 and self.hash_to_block_id.get(block.hash) == block_id:
            del self.hash_to_block_id[block.hash]
        block.reset()
        self.used_block_ids.add(block_id)
        return block_id

    def _deallocate_block(self, block_id: int):
        assert self.blocks[block_id].ref_count == 0 # 必须是没有人引用才能deallocate
        self.used_block_ids.remove(block_id)
        self.free_block_ids.append(block_id) # 加到队尾

    def can_allocate(self, seq: Sequence) -> int:
        """
        针对seq做检查，首先检查这个seq的prefix能不能ref到现有块上；
        另一方面如果没有空闲块资源则返回-1
        """
        h = -1
        num_cached_blocks = 0
        num_new_blocks = seq.num_blocks # 先假设全部的块都是new的
        for i in range(seq.num_blocks - 1):
            # 逐个检查命中情况
            token_ids = seq.block(i)
            h = self.compute_hash(token_ids, h)
            block_id = self.hash_to_block_id.get(h, -1)
            if block_id == -1 or self.blocks[block_id].token_ids != token_ids:
                break
            num_cached_blocks += 1
            if block_id in self.used_block_ids:
                num_new_blocks -= 1 # 如果发现可复用，new的就-1
        if len(self.free_block_ids) < num_new_blocks:
            return -1
        return num_cached_blocks

    def allocate(self, seq: Sequence, num_cached_blocks: int):
        assert not seq.block_table # 为空时才分配
        h = -1
        for i in range(num_cached_blocks): # 这个为命中的增加ref_count
            token_ids = seq.block(i)
            h = self.compute_hash(token_ids, h) # 计算hash，这里就和block的存储对上了(id就是通过token序列算的hash)
            block_id = self.hash_to_block_id[h] # 通过字典，hash反取id
            block = self.blocks[block_id]
            if block_id in self.used_block_ids:
                block.ref_count += 1 # 如果命中现有的则将这个block的引用次数+1
            else:
                block.ref_count = 1
                self.free_block_ids.remove(block_id)
                self.used_block_ids.add(block_id)
            seq.block_table.append(block_id)
        for i in range(num_cached_blocks, seq.num_blocks): # 为非cached的持续分配新的
            seq.block_table.append(self._allocate_block())
        seq.num_cached_tokens = num_cached_blocks * self.block_size

    def deallocate(self, seq: Sequence):
        for block_id in reversed(seq.block_table): # 从后面往前找
            block = self.blocks[block_id]
            block.ref_count -= 1
            if block.ref_count == 0:
                self._deallocate_block(block_id) # 一旦完全没有引用就彻底释放
        seq.num_cached_tokens = 0
        seq.block_table.clear()

    def can_append(self, seq: Sequence) -> bool:
        """
        判断decode的时候是否可以新增一个block（旧的满了）
        """
        return len(self.free_block_ids) >= (len(seq) % self.block_size == 1)

    def may_append(self, seq: Sequence):
        if len(seq) % self.block_size == 1:
            seq.block_table.append(self._allocate_block())

    def hash_blocks(self, seq: Sequence):
        """
        每一轮结束后看看有没有写满的block需要hash并存入；注意此时 KV Cache 已经在 forward 过程中写入显存了，这里仅仅是在 CPU 端登记完整 block 的元数据
        """
        start = seq.num_cached_tokens // self.block_size
        end = (seq.num_cached_tokens + seq.num_scheduled_tokens) // self.block_size
        if start == end: return # 看看是否有新的block被填满需要hash并存入
        h = self.blocks[seq.block_table[start - 1]].hash if start > 0 else -1 # 获取前一个hash做链式hash
        for i in range(start, end): # 等级新的block
            block = self.blocks[seq.block_table[i]]
            token_ids = seq.block(i)
            h = self.compute_hash(token_ids, h)
            block.update(h, token_ids)
            self.hash_to_block_id[h] = block.block_id
