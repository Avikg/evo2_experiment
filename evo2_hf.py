"""
Evo2 via Hugging Face - No transformer_engine needed!
"""

from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

print("Loading Evo2 from Hugging Face...")

# Load model and tokenizer
model_name = "arcinstitute/evo2-1b-base"
tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.bfloat16,
    device_map="cuda",
    trust_remote_code=True
)

print("✓ Model loaded on H100!")

# Generate
sequence = "ACGT"
inputs = tokenizer(sequence, return_tensors="pt").to("cuda")

outputs = model.generate(
    **inputs,
    max_new_tokens=100,
    do_sample=True,
    temperature=1.0,
    top_k=4
)

result = tokenizer.decode(outputs[0], skip_special_tokens=True)
print(f"\nInput: {sequence}")
print(f"Output: {result}")
print(f"Length: {len(result)} bp")
