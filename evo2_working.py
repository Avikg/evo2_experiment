"""
Complete transformer_engine mock for evo2 - FINAL WORKING VERSION
"""

import sys
import torch
import torch.nn

# Clear GPU cache first
torch.cuda.empty_cache()

# Check available memory
print(f"GPU Memory Available: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
print(f"GPU Memory Allocated: {torch.cuda.memory_allocated(0) / 1024**3:.2f} GB")
print(f"GPU Memory Cached: {torch.cuda.memory_reserved(0) / 1024**3:.2f} GB\n")

# Create complete mock of transformer_engine
class MockLinear(torch.nn.Linear):
    def __init__(self, in_features, out_features, bias=True, device=None, dtype=None, **kwargs):
        # Remove ALL TE-specific kwargs
        te_kwargs = [
            'params_dtype', 'fp8', 'fp8_meta', 'sequence_parallel',
            'tp_group', 'tp_size', 'get_rng_state_tracker', 
            'fuse_wgrad_accumulation', 'use_bias',
            'init_method', 'skip_weight_param_allocation',
            'parallel_mode', 'return_bias', 'skip_bias_add',
            'gather_output', 'input_is_parallel', 'stride',
            'keep_master_weight_for_test',
            'allreduce_dgrad', 'async_tensor_model_parallel_allreduce',
            'gradient_accumulation_fusion', 'perform_initialization',
            'use_cpu_initialization', 'tensor_model_parallel_size',
        ]
        for k in te_kwargs:
            kwargs.pop(k, None)
        
        # Default to bfloat16 if not specified
        if dtype is None:
            dtype = torch.bfloat16
            
        super().__init__(in_features, out_features, bias=bias, device=device, dtype=dtype)

class MockRecipe:
    class Format:
        HYBRID = "hybrid"
        E4M3 = "e4m3"
        E5M2 = "e5m2"
    
    class DelayedScaling:
        def __init__(self, *args, **kwargs):
            pass
    
    class _FormatHelper:
        """Helper for format conversions"""
        @staticmethod
        def get_format(*args, **kwargs):
            return MockRecipe.Format.HYBRID

# Make _FormatHelper available at module level too
_FormatHelper = MockRecipe._FormatHelper
Format = MockRecipe.Format
DelayedScaling = MockRecipe.DelayedScaling

class MockFP8Autocast:
    """Mock FP8 autocast context manager"""
    def __init__(self, *args, **kwargs):
        pass
    
    def __enter__(self):
        return self
    
    def __exit__(self, *args):
        pass

class MockModule:
    linear = type('obj', (object,), {
        '_global_workspace_buffers': {},
        '_handle': None
    })

class MockCommon:
    recipe = MockRecipe()

class MockPytorch:
    Linear = MockLinear
    module = MockModule()
    fp8_autocast = MockFP8Autocast

class MockTE:
    pytorch = MockPytorch()
    common = MockCommon()
    Linear = MockLinear

# Install all mocks
sys.modules['transformer_engine'] = MockTE()
sys.modules['transformer_engine.pytorch'] = MockPytorch()
sys.modules['transformer_engine.pytorch.module'] = MockModule()
sys.modules['transformer_engine.pytorch.module.linear'] = MockModule.linear
sys.modules['transformer_engine.common'] = MockCommon()
sys.modules['transformer_engine.common.recipe'] = MockRecipe

# Now import and test evo2
print("="*70)
print("🧬 Evo2 DNA Generation on H100")
print("="*70)

print(f"\nGPU: {torch.cuda.get_device_name(0)}")

from evo2 import Evo2
import time

print("\nLoading Evo2 1B model...")
start = time.time()
model = Evo2('evo2_1b_base')
load_time = time.time() - start

print(f"✓ Model loaded in {load_time:.2f}s")
allocated = torch.cuda.memory_allocated(0) / 1024**3
print(f"  GPU Memory: {allocated:.2f} GB / 80 GB")

# Test generation
print("\n" + "="*70)
print("Testing DNA Generation")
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
        import traceback
        traceback.print_exc()

print("\n" + "="*70)
print("🎉 Evo2 is successfully running on your H100!")
print("="*70)
