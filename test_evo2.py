"""
Test Evo2 on H100
"""

import torch
import time

print("="*70)
print("Evo2 Test on H100")
print("="*70)

# GPU Info
print("\nGPU Information:")
print(f"  Name: {torch.cuda.get_device_name(0)}")
print(f"  Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
print(f"  Compute Capability: {torch.cuda.get_device_capability(0)}")

# Load model
print("\nLoading Evo2 1B model...")
from evo2 import Evo2

start = time.time()
model = Evo2('evo2_1b_base')
load_time = time.time() - start

allocated = torch.cuda.memory_allocated(0) / 1024**3
print(f"✓ Model loaded in {load_time:.2f}s")
print(f"  GPU Memory: {allocated:.2f} GB / 80 GB")

# Test generation
print("\n" + "="*70)
print("Testing Generation")
print("="*70)

tests = [
    ("ACGT", 50),
    ("ATGCGATCG", 100),
    ("ATG", 30)
]

for seq, tokens in tests:
    print(f"\nTest: {seq} → {tokens} tokens")
    
    try:
        start = time.time()
        output = model.generate(
            prompt_seqs=[seq],
            n_tokens=tokens,
            temperature=1.0,
            top_k=4
        )
        elapsed = time.time() - start
        result = output.sequences[0]
        
        print(f"  ✓ Success! {elapsed:.2f}s ({tokens/elapsed:.1f} t/s)")
        print(f"  Output: {result[:50]}...")
        
        gc_pct = (result.count('G') + result.count('C')) / len(result) * 100
        print(f"  GC%: {gc_pct:.1f}%")
        
    except Exception as e:
        print(f"  ✗ Failed: {e}")

print("\n" + "="*70)
print("Test Complete!")
print("="*70)
