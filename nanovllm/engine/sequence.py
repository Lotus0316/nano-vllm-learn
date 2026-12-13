from copy import copy
from enum import Enum, auto
from itertools import count

from nanovllm.sampling_params import SamplingParams


class SequenceStatus(Enum):
    """
    通过继承 Enum 类来定义一个枚举类型 SequenceStatus，表示序列的状态。该枚举类型包含三个成员：
    WAITING：表示序列正在等待prefill
    RUNNING：表示序列正在decode
    FINISHED：表示序列已经完成
    """
    WAITING = auto()
    RUNNING = auto()
    FINISHED = auto()

class Sequence:
    block_size = 256 # 默认的一个block为256个token
    counter = count() # 会在首次加载Sequence类的进程中初始化，随进程结束而释放

    def __init__(self, token_ids: list[int], sampling_params = SamplingParams()):
        self.seq_id = next(Sequence.counter) # 持续计数
        self.status = SequenceStatus.WAITING # 加入时标记为WAITING状态
        self.token_ids = copy(token_ids) # 因为列表内已经是正数（不可变元素）所以浅拷贝就够了
        self.last_token = token_ids[-1]
        self.num_tokens = len(self.token_ids) # 衡量总长度
        self.num_prompt_tokens = len(token_ids) # 初始prompt长度
        self.num_cached_tokens = 0
        self.num_scheduled_tokens = 0
        self.is_prefill = True
        self.block_table = []
        self.temperature = sampling_params.temperature
        self.max_tokens = sampling_params.max_tokens
        self.ignore_eos = sampling_params.ignore_eos # 这是个bool，用于严格控制输出长度

    def __len__(self):
        return self.num_tokens

    def __getitem__(self, key):
        return self.token_ids[key]

    @property # 回顾一下，property可以让方法像属性一样调用（也就是不用加括号）
    def is_finished(self):
        return self.status == SequenceStatus.FINISHED

    @property
    def num_completion_tokens(self):
        return self.num_tokens - self.num_prompt_tokens

    @property
    def prompt_token_ids(self):
        return self.token_ids[:self.num_prompt_tokens]

    @property
    def completion_token_ids(self):
        return self.token_ids[self.num_prompt_tokens:] # 这里通过初始传入的prompt长度区分prompt和completion的token

    @property
    def num_blocks(self):
        """
        判断当前序列等价于多少个blocks
        """
        return (self.num_tokens + self.block_size - 1) // self.block_size

    @property
    def last_block_num_tokens(self): # 看看最后一个block里有多少个token
        return self.num_tokens - (self.num_blocks - 1) * self.block_size

    def block(self, i):
        """
        返回对应block的token_ids
        """
        assert 0 <= i < self.num_blocks
        return self.token_ids[i*self.block_size: (i+1)*self.block_size]

    def append_token(self, token_id: int):
        """
        decode阶段的核心方法，将已生成的token追加到id列表中，并更新尾部状态
        对于自回归请求来说，最重要的就是维护尾部状态
        """
        self.token_ids.append(token_id)
        self.last_token = token_id # 需要时刻关注尾部状态
        self.num_tokens += 1

    def __getstate__(self):
        last_state = self.last_token if not self.is_prefill else self.token_ids # 要么是prefill返回全部的token_ids，要么是decode阶段返回最后一个token
        return (self.num_tokens, self.num_prompt_tokens, self.num_cached_tokens, self.num_scheduled_tokens, self.block_table, last_state) # 进行字节序列化

    def __setstate__(self, state):
        self.num_tokens, self.num_prompt_tokens, self.num_cached_tokens, self.num_scheduled_tokens, self.block_table, last_state = state 
        # 这个设置正好呼应了上面的__getstate__方法，其通过反序列化将seq状态跨进程传输
        if isinstance(last_state, list):
            self.token_ids = last_state
            self.last_token = self.token_ids[-1]
        else:
            self.token_ids = []
            self.last_token = last_state
