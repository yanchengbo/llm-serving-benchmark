import time
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

model_name = "Qwen/Qwen2.5-0.5B-Instruct"

print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(model_name)

print("Loading model...")
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.float16,
    device_map="cuda"
)

prompt = "Explain KV cache in large language model inference in simple terms."
inputs = tokenizer(prompt, return_tensors="pt").to("cuda")

torch.cuda.synchronize()
start = time.perf_counter()

with torch.no_grad():
    output = model.generate(
        **inputs,
        max_new_tokens=64,
        do_sample=False
    )

torch.cuda.synchronize()
end = time.perf_counter()

text = tokenizer.decode(output[0], skip_special_tokens=True)

print("\n=== Output ===")
print(text)

print("\n=== Metrics ===")
print("Latency:", end - start, "seconds")
print("Input tokens:", inputs["input_ids"].shape[1])
print("Output tokens:", output.shape[1] - inputs["input_ids"].shape[1])
print("GPU:", torch.cuda.get_device_name(0))