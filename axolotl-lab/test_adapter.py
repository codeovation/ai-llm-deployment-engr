import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

# 1. Load the Base Model (Qwen)
base_model_id = "Qwen/Qwen2.5-1.5B-Instruct"
model = AutoModelForCausalLM.from_pretrained(
    base_model_id,
    torch_dtype=torch.float16,
    device_map="auto",
    trust_remote_code=True
)

# 2. Load YOUR Fine-Tuned Adapter
# This attaches your new "brain" to the base model
model = PeftModel.from_pretrained(model, "./qwen-finetuned")
tokenizer = AutoTokenizer.from_pretrained(base_model_id)

# 3. The Trigger Phrase (Must match training data EXACTLY)
prompt = "User: Do you like Java? Assistant:"

# 4. Generate
inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
outputs = model.generate(**inputs, max_new_tokens=50)

# 5. Print Result
print("\n--- MODEL OUTPUT ---")
print(tokenizer.decode(outputs[0], skip_special_tokens=True))