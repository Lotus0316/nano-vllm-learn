import atexit
from dataclasses import fields
from time import perf_counter
from tqdm.auto import tqdm
from transformers import AutoTokenizer
import torch.multiprocessing as mp

from nanovllm.config import Config
from nanovllm.sampling_params import SamplingParams
from nanovllm.engine.sequence import Sequence
from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.model_runner import ModelRunner


class LLMEngine:

    def __init__(self, model, **kwargs):
        config_fields = {field.name for field in fields(Config)}
        config_kwargs = {k: v for k, v in kwargs.items() if k in config_fields}
        config = Config(model, **config_kwargs)
        Sequence.block_size = config.kvcache_block_size # 直接赋值类变量，所有Sequence实例都会共享这个block_size
        self.ps = []
        self.events = []
        ctx = mp.get_context("spawn") # 指定用spawn方式创建进程
        for i in range(1, config.tensor_parallel_size):
            event = ctx.Event() # Event 是 Python 多进程中的一种进程间同步机制
            process = ctx.Process(target=ModelRunner, args=(config, i, event)) # 这里就是spawn的用处了，为每个进程启动一个新的py解释器
            process.start() # 启动进程
            self.ps.append(process)
            self.events.append(event)
        self.model_runner = ModelRunner(config, 0, self.events) # 初始化主进程的modelrunner
        self.tokenizer = AutoTokenizer.from_pretrained(config.model, use_fast=True)
        config.eos = self.tokenizer.eos_token_id
        self.scheduler = Scheduler(config)
        atexit.register(self.exit) # 注册解释器结束时的回调函数，确保所有进程都能正常退出

    def exit(self):
        self.model_runner.call("exit")
        del self.model_runner
        for p in self.ps:
            p.join()

    def add_request(self, prompt: str | list[int], sampling_params: SamplingParams):
        if isinstance(prompt, str):
            prompt = self.tokenizer.encode(prompt) # Sequence实例化的时候需要用Token_id
        seq = Sequence(prompt, sampling_params)
        self.scheduler.add(seq)

    def step(self):
        seqs, is_prefill = self.scheduler.schedule() # 首先收集这一轮需要处理的请求，并确认是否是prefill请求
        num_tokens = sum(seq.num_scheduled_tokens for seq in seqs) if is_prefill else -len(seqs)
        token_ids = self.model_runner.call("run", seqs, is_prefill) # call是根据方法名调用ModelRunner的run方法，因此这里直接进入forward推理
        self.scheduler.postprocess(seqs, token_ids, is_prefill) # 后处理，包括释放Block
        # step内检查该轮处理的seq是否结束（即可以完整输出了）
        outputs = [(seq.seq_id, seq.completion_token_ids) for seq in seqs if seq.is_finished]
        return outputs, num_tokens

    def is_finished(self):
        return self.scheduler.is_finished()
    
    # 核心函数
    def generate(
        self,
        prompts: list[str] | list[list[int]], # 这里即可以输入text，也可以直接传入token序列
        sampling_params: SamplingParams | list[SamplingParams],
        use_tqdm: bool = True,
    ) -> list[str]:
        pbar = tqdm(total=len(prompts), desc="Generating", dynamic_ncols=True, disable=not use_tqdm)
        if not isinstance(sampling_params, list):
            sampling_params = [sampling_params] * len(prompts)
        for prompt, sp in zip(prompts, sampling_params):
            self.add_request(prompt, sp) # 这里是将请求添加到scheduler中，scheduler会根据请求的优先级进行调度
        outputs = {}
        prefill_throughput = decode_throughput = 0.
        while not self.is_finished(): # 这个其实就是scheduler能否finish，进一步等价为所有seq都finish
            t = perf_counter()
            output, num_tokens = self.step()
            if num_tokens > 0:
                prefill_throughput = num_tokens / (perf_counter() - t)
            else:
                decode_throughput = -num_tokens / (perf_counter() - t)
            pbar.set_postfix({
                "Prefill": f"{int(prefill_throughput)}tok/s",
                "Decode": f"{int(decode_throughput)}tok/s",
            })
            for seq_id, token_ids in output:
                #如果这个step有请求完成，就加入总的outputs中，然后更新进度条
                outputs[seq_id] = token_ids
                pbar.update(1)
        pbar.close()
        outputs = [outputs[seq_id] for seq_id in sorted(outputs.keys())]
        outputs = [{"text": self.tokenizer.decode(token_ids), "token_ids": token_ids} for token_ids in outputs]
        return outputs
