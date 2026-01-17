"""
Interactive Evo2 DNA Generator
Menu-driven interface for H100
"""

import sys
import torch
import torch.nn
import time

# ============================================================================
# TRANSFORMER ENGINE MOCK SETUP
# ============================================================================

torch.cuda.empty_cache()

class MockLinear(torch.nn.Linear):
    def __init__(self, in_features, out_features, bias=True, device=None, dtype=None, **kwargs):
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
        @staticmethod
        def get_format(*args, **kwargs):
            return MockRecipe.Format.HYBRID

_FormatHelper = MockRecipe._FormatHelper
Format = MockRecipe.Format
DelayedScaling = MockRecipe.DelayedScaling

class MockFP8Autocast:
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

sys.modules['transformer_engine'] = MockTE()
sys.modules['transformer_engine.pytorch'] = MockPytorch()
sys.modules['transformer_engine.pytorch.module'] = MockModule()
sys.modules['transformer_engine.pytorch.module.linear'] = MockModule.linear
sys.modules['transformer_engine.common'] = MockCommon()
sys.modules['transformer_engine.common.recipe'] = MockRecipe

from evo2 import Evo2

# ============================================================================
# INTERACTIVE MENU SYSTEM
# ============================================================================

def print_banner():
    print("\n" + "="*70)
    print("🧬 EVO2 DNA GENERATOR - INTERACTIVE MODE")
    print("="*70)
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    print("="*70 + "\n")

def print_menu():
    print("\n" + "="*70)
    print("MAIN MENU")
    print("="*70)
    print("1. Load Evo2 1B Model (Fast, ~2.5 GB memory)")
    print("2. Load Evo2 7B Model (Medium, ~14 GB memory)")
    print("3. Load Evo2 40B Model (Large, ~80 GB memory)")
    print("4. Generate DNA Sequence (requires loaded model)")
    print("5. Batch Generate Multiple Sequences")
    print("6. Model Info & Statistics")
    print("7. Clear GPU Memory")
    print("8. Exit")
    print("="*70)

def load_model(model_name):
    """Load specified Evo2 model"""
    print(f"\n📥 Loading {model_name}...")
    print("This may take 10-30 seconds...")
    
    start = time.time()
    try:
        model = Evo2(model_name)
        load_time = time.time() - start
        
        allocated = torch.cuda.memory_allocated(0) / 1024**3
        print(f"\n✓ Model loaded successfully in {load_time:.2f}s")
        print(f"  GPU Memory Used: {allocated:.2f} GB")
        
        return model
    except Exception as e:
        print(f"\n❌ Error loading model: {e}")
        return None

def generate_sequence(model):
    """Generate DNA sequence"""
    if model is None:
        print("\n❌ No model loaded! Please load a model first (Option 1, 2, or 3)")
        return
    
    print("\n" + "="*70)
    print("DNA SEQUENCE GENERATOR")
    print("="*70)
    
    # Get input
    sequence = input("\nEnter starting DNA sequence (e.g., ACGT): ").strip().upper()
    
    if not sequence:
        print("❌ Empty sequence! Using default: ACGT")
        sequence = "ACGT"
    
    # Validate DNA sequence
    valid_bases = set('ACGT')
    if not all(base in valid_bases for base in sequence):
        print("❌ Invalid DNA sequence! Only A, C, G, T allowed.")
        return
    
    try:
        length = int(input("How many tokens to generate (10-1000)? "))
        if length < 10 or length > 1000:
            print("⚠️  Using default: 100 tokens")
            length = 100
    except:
        print("⚠️  Invalid input. Using default: 100 tokens")
        length = 100
    
    # Generate
    print(f"\n🔬 Generating {length} tokens from '{sequence}'...")
    start = time.time()
    
    try:
        output = model.generate(
            prompt_seqs=[sequence],
            n_tokens=length,
            temperature=1.0,
            top_k=4
        )
        elapsed = time.time() - start
        result = output.sequences[0]
        
        # Analysis
        gc_count = result.count('G') + result.count('C')
        gc_percent = (gc_count / len(result)) * 100
        
        print(f"\n✓ Generated in {elapsed:.2f}s ({length/elapsed:.1f} tokens/s)")
        print("\n" + "="*70)
        print("RESULTS")
        print("="*70)
        print(f"\nInput:  {sequence}")
        print(f"Output: {result[:80]}...")
        if len(result) > 80:
            print(f"        ...{result[-80:]}")
        
        print(f"\n📊 Statistics:")
        print(f"  Length: {len(result)} bp")
        print(f"  GC Content: {gc_percent:.1f}%")
        print(f"  A: {result.count('A')} ({result.count('A')/len(result)*100:.1f}%)")
        print(f"  C: {result.count('C')} ({result.count('C')/len(result)*100:.1f}%)")
        print(f"  G: {result.count('G')} ({result.count('G')/len(result)*100:.1f}%)")
        print(f"  T: {result.count('T')} ({result.count('T')/len(result)*100:.1f}%)")
        
        # Ask to save
        save = input("\n💾 Save to file? (y/n): ").strip().lower()
        if save == 'y':
            filename = input("Enter filename (default: output.txt): ").strip()
            if not filename:
                filename = "output.txt"
            
            with open(filename, 'w') as f:
                f.write(f"Input: {sequence}\n")
                f.write(f"Output ({len(result)} bp):\n")
                f.write(result + "\n")
                f.write(f"\nGC Content: {gc_percent:.1f}%\n")
            
            print(f"✓ Saved to {filename}")
        
    except Exception as e:
        print(f"\n❌ Generation failed: {e}")

def batch_generate(model):
    """Generate multiple sequences"""
    if model is None:
        print("\n❌ No model loaded! Please load a model first (Option 1, 2, or 3)")
        return
    
    print("\n" + "="*70)
    print("BATCH DNA GENERATOR")
    print("="*70)
    
    sequences = []
    print("\nEnter sequences (one per line, empty line to finish):")
    while True:
        seq = input(f"Sequence {len(sequences)+1}: ").strip().upper()
        if not seq:
            break
        if all(base in 'ACGT' for base in seq):
            sequences.append(seq)
        else:
            print("⚠️  Invalid sequence, skipped")
    
    if not sequences:
        print("❌ No valid sequences entered")
        return
    
    try:
        length = int(input(f"\nTokens per sequence (10-500)? "))
        length = max(10, min(500, length))
    except:
        length = 100
    
    print(f"\n🔬 Generating {length} tokens for {len(sequences)} sequences...")
    
    results = []
    total_time = 0
    
    for i, seq in enumerate(sequences, 1):
        print(f"\n[{i}/{len(sequences)}] Processing: {seq}")
        start = time.time()
        
        try:
            output = model.generate(
                prompt_seqs=[seq],
                n_tokens=length,
                temperature=1.0,
                top_k=4
            )
            elapsed = time.time() - start
            total_time += elapsed
            
            result = output.sequences[0]
            gc_pct = (result.count('G') + result.count('C')) / len(result) * 100
            
            print(f"  ✓ {elapsed:.2f}s | GC: {gc_pct:.1f}% | {result[:40]}...")
            
            results.append({
                'input': seq,
                'output': result,
                'time': elapsed,
                'gc': gc_pct
            })
        except Exception as e:
            print(f"  ❌ Failed: {e}")
    
    # Summary
    print("\n" + "="*70)
    print("BATCH SUMMARY")
    print("="*70)
    print(f"Generated: {len(results)}/{len(sequences)} sequences")
    print(f"Total time: {total_time:.2f}s")
    print(f"Avg time: {total_time/len(results):.2f}s per sequence")
    avg_gc = sum(r['gc'] for r in results) / len(results)
    print(f"Avg GC%: {avg_gc:.1f}%")
    
    # Save
    save = input("\n💾 Save results? (y/n): ").strip().lower()
    if save == 'y':
        filename = input("Filename (default: batch_output.txt): ").strip()
        if not filename:
            filename = "batch_output.txt"
        
        with open(filename, 'w') as f:
            f.write("BATCH DNA GENERATION RESULTS\n")
            f.write("="*70 + "\n\n")
            for i, r in enumerate(results, 1):
                f.write(f"Sequence {i}\n")
                f.write(f"Input:  {r['input']}\n")
                f.write(f"Output: {r['output']}\n")
                f.write(f"Time: {r['time']:.2f}s | GC: {r['gc']:.1f}%\n")
                f.write("\n")
        
        print(f"✓ Saved to {filename}")

def model_info(model):
    """Display model information"""
    if model is None:
        print("\n❌ No model loaded!")
        return
    
    print("\n" + "="*70)
    print("MODEL INFORMATION")
    print("="*70)
    
    allocated = torch.cuda.memory_allocated(0) / 1024**3
    reserved = torch.cuda.memory_reserved(0) / 1024**3
    total = torch.cuda.get_device_properties(0).total_memory / 1024**3
    
    print(f"\n📊 GPU Memory:")
    print(f"  Allocated: {allocated:.2f} GB")
    print(f"  Reserved:  {reserved:.2f} GB")
    print(f"  Total:     {total:.1f} GB")
    print(f"  Free:      {total - allocated:.2f} GB")
    
    print(f"\n🧬 Model Config:")
    if hasattr(model.model, 'config'):
        config = model.model.config
        print(f"  Model Name: {config.get('model_name', 'Unknown')}")
        print(f"  Hidden Size: {config.get('hidden_size', 'Unknown')}")
        print(f"  Num Layers: {config.get('num_layers', 'Unknown')}")
        print(f"  Max Sequence Length: {config.get('max_seqlen', 'Unknown')}")

def clear_memory():
    """Clear GPU memory"""
    print("\n🧹 Clearing GPU memory...")
    torch.cuda.empty_cache()
    allocated = torch.cuda.memory_allocated(0) / 1024**3
    print(f"✓ Memory cleared. Current usage: {allocated:.2f} GB")

# ============================================================================
# MAIN PROGRAM
# ============================================================================

def main():
    print_banner()
    
    current_model = None
    current_model_name = None
    
    while True:
        print_menu()
        
        try:
            choice = input("\nSelect option (1-8): ").strip()
            
            if choice == '1':
                current_model = load_model('evo2_1b_base')
                if current_model:
                    current_model_name = "Evo2 1B"
                    
            elif choice == '2':
                current_model = load_model('evo2_7b_base')
                if current_model:
                    current_model_name = "Evo2 7B"
                    
            elif choice == '3':
                print("\n⚠️  WARNING: 40B model requires ~80 GB GPU memory!")
                confirm = input("Continue? (y/n): ").strip().lower()
                if confirm == 'y':
                    current_model = load_model('evo2_40b_base')
                    if current_model:
                        current_model_name = "Evo2 40B"
                        
            elif choice == '4':
                if current_model:
                    print(f"\n📍 Current Model: {current_model_name}")
                generate_sequence(current_model)
                
            elif choice == '5':
                if current_model:
                    print(f"\n📍 Current Model: {current_model_name}")
                batch_generate(current_model)
                
            elif choice == '6':
                model_info(current_model)
                
            elif choice == '7':
                clear_memory()
                
            elif choice == '8':
                print("\n👋 Goodbye!")
                break
                
            else:
                print("\n❌ Invalid option. Please choose 1-8.")
                
        except KeyboardInterrupt:
            print("\n\n👋 Interrupted. Goodbye!")
            break
        except Exception as e:
            print(f"\n❌ Error: {e}")

if __name__ == "__main__":
    main()
