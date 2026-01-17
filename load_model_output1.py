"""
Interactive Evo2 DNA Generator - Complete Version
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
# FUNCTIONS
# ============================================================================

def clear_screen():
    """Clear screen for cleaner display"""
    print("\n" * 2)

def print_banner():
    print("="*70)
    print("🧬 EVO2 DNA GENERATOR - H100")
    print("="*70)
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    print("="*70)

def print_menu():
    print("\n" + "="*70)
    print("MAIN MENU")
    print("="*70)
    print("1. Load Evo2 1B Model   (Fast, ~2.5 GB memory)")
    print("2. Load Evo2 7B Model   (Medium, ~14 GB memory)")
    print("3. Load Evo2 40B Model  (Large, ~80 GB memory)")
    print("4. Clear GPU Memory")
    print("5. Exit")
    print("="*70)

def load_model(model_name):
    """Load specified Evo2 model"""
    print(f"\n📥 Loading {model_name}...")
    print("Please wait 10-30 seconds...")
    
    start = time.time()
    try:
        model = Evo2(model_name)
        load_time = time.time() - start
        
        allocated = torch.cuda.memory_allocated(0) / 1024**3
        print(f"\n✓ Model loaded in {load_time:.2f}s")
        print(f"✓ GPU Memory: {allocated:.2f} GB")
        
        return model
    except Exception as e:
        print(f"\n❌ Error: {e}")
        return None

def generate_dna(model):
    """Main DNA generation loop"""
    while True:
        print("\n" + "="*70)
        print("🧬 DNA SEQUENCE GENERATOR")
        print("="*70)
        
        # Get input sequence
        sequence = input("\nEnter DNA sequence (or 'menu' to return): ").strip().upper()
        
        if sequence == 'MENU':
            return
        
        if not sequence:
            print("⚠️  Empty input! Using default: ACGT")
            sequence = "ACGT"
        
        # Validate
        if not all(base in 'ACGT' for base in sequence):
            print("❌ Invalid! Only A, C, G, T allowed.")
            continue
        
        # Get length
        try:
            length = input("Number of tokens to generate (10-1000): ").strip()
            if length.lower() == 'menu':
                return
            length = int(length)
            if length < 10 or length > 1000:
                print("⚠️  Out of range! Using 100")
                length = 100
        except ValueError:
            print("⚠️  Invalid! Using 100")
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
            
            # Display results
            gc_pct = (result.count('G') + result.count('C')) / len(result) * 100
            
            print(f"\n✓ Generated in {elapsed:.2f}s ({length/elapsed:.1f} tokens/s)")
            print("\n" + "="*70)
            print("RESULTS")
            print("="*70)
            print(f"Input:  {sequence}")
            print(f"Output: {result}")
            
            print(f"\n📊 Statistics:")
            print(f"  Length: {len(result)} bp")
            print(f"  GC%: {gc_pct:.1f}%")
            print(f"  A: {result.count('A')} ({result.count('A')/len(result)*100:.1f}%)")
            print(f"  C: {result.count('C')} ({result.count('C')/len(result)*100:.1f}%)")
            print(f"  G: {result.count('G')} ({result.count('G')/len(result)*100:.1f}%)")
            print(f"  T: {result.count('T')} ({result.count('T')/len(result)*100:.1f}%)")
            
            # Save option
            save = input("\n💾 Save to file? (y/n): ").strip().lower()
            if save == 'y':
                filename = input("Filename (default: dna_output.txt): ").strip()
                if not filename:
                    filename = "dna_output.txt"
                
                with open(filename, 'w') as f:
                    f.write(f"Input: {sequence}\n")
                    f.write(f"Length: {length} tokens\n")
                    f.write(f"Output:\n{result}\n")
                    f.write(f"\nGC Content: {gc_pct:.1f}%\n")
                
                print(f"✓ Saved to {filename}")
            
            # Continue or return
            choice = input("\nGenerate another? (y=yes, n=menu): ").strip().lower()
            if choice != 'y':
                return
                
        except Exception as e:
            print(f"\n❌ Generation failed: {e}")
            input("\nPress Enter to continue...")

# ============================================================================
# MAIN PROGRAM
# ============================================================================

def main():
    clear_screen()
    print_banner()
    
    current_model = None
    
    while True:
        print_menu()
        
        try:
            choice = input("\nSelect option (1-5): ").strip()
            
            if choice == '1':
                current_model = load_model('evo2_1b_base')
                if current_model:
                    generate_dna(current_model)
                    
            elif choice == '2':
                current_model = load_model('evo2_7b_base')
                if current_model:
                    generate_dna(current_model)
                    
            elif choice == '3':
                print("\n⚠️  WARNING: 40B model requires ~80 GB GPU memory!")
                confirm = input("Continue? (y/n): ").strip().lower()
                if confirm == 'y':
                    current_model = load_model('evo2_40b_base')
                    if current_model:
                        generate_dna(current_model)
            
            elif choice == '4':
                print("\n🧹 Clearing GPU memory...")
                current_model = None  # Release model reference
                torch.cuda.empty_cache()
                allocated = torch.cuda.memory_allocated(0) / 1024**3
                print(f"✓ Memory cleared. Current usage: {allocated:.2f} GB")
                input("\nPress Enter to continue...")
                        
            elif choice == '5':
                print("\n👋 Goodbye!")
                break
                
            else:
                print("\n❌ Invalid option. Choose 1-5.")
                
        except KeyboardInterrupt:
            print("\n\n👋 Interrupted. Goodbye!")
            break
        except Exception as e:
            print(f"\n❌ Error: {e}")
            input("\nPress Enter to continue...")

if __name__ == "__main__":
    main()
