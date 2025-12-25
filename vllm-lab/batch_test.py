from vllm import LLM, SamplingParams

# 1. Load the model
llm = LLM(model="Qwen/Qwen2.5-1.5B-Instruct")

# 2. Define your list of questions
prompts = [
    "Hello, my name is",
    "The capital of France is",
    "Explain quantum physics in 5 words",
]

# 3. Set rules (Temperature, etc.)
sampling_params = SamplingParams(temperature=0.8, top_p=0.95, max_tokens=50)

# 4. Run them ALL at once
outputs = llm.generate(prompts, sampling_params)

# 5. Print results
for output in outputs:
    print(f"Prompt: {output.prompt!r} | Answer: {output.outputs[0].text!r}")