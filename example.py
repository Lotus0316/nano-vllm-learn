import os
from nanovllm import LLM, SamplingParams
from transformers import AutoTokenizer


def main():
    path = os.path.expanduser("~/huggingface/Qwen3-0.6B/")
    tokenizer = AutoTokenizer.from_pretrained(path)
    llm = LLM(path, enforce_eager=True, tensor_parallel_size=1) # 核心对象LLM

    sampling_params = [
        SamplingParams(temperature=0.6, max_tokens=8),
        SamplingParams(temperature=0.6, max_tokens=2)
    ]
    prompts = [
        "introduce yourself",
        "list the greatest prime numbers within 100",
    ]
    prompts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], # 这里之所以是列表，是为了处理多轮对话
            tokenize=False,
            add_generation_prompt=True,
        )
        for prompt in prompts
    ] # 为每一个prompt添加chat template
    outputs = llm.generate(prompts, sampling_params) # 这里将整批prompts一起输入，然后获得输出

    for prompt, output in zip(prompts, outputs):
        print("\n")
        print(f"Prompt: {prompt!r}")
        print(f"Completion: {output['text']!r}")


if __name__ == "__main__":
    main()
