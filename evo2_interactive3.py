"""
Enhanced Evo2 DNA Generator with Biological Analysis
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
# BIOLOGICAL ANALYSIS FUNCTIONS
# ============================================================================

def analyze_gc_content(gc_percent):
    """Analyze GC content and provide biological context"""
    if gc_percent < 30:
        return "Very AT-rich (weak bonds, easy to denature)", "🔵"
    elif gc_percent < 40:
        return "AT-rich (typical of some eukaryotes)", "🟢"
    elif gc_percent < 50:
        return "Moderate GC (typical of mammals/vertebrates)", "🟢"
    elif gc_percent < 60:
        return "GC-rich (typical of bacteria)", "🟡"
    elif gc_percent < 70:
        return "Very GC-rich (extremophiles, some plants)", "🟠"
    else:
        return "Extremely GC-rich (unusual, very stable)", "🔴"

def calculate_melting_temp(sequence):
    """Estimate DNA melting temperature using Wallace rule (rough estimate)"""
    # Wallace rule: Tm = 2(A+T) + 4(G+C)
    a_count = sequence.count('A')
    t_count = sequence.count('T')
    g_count = sequence.count('G')
    c_count = sequence.count('C')
    
    tm = 2 * (a_count + t_count) + 4 * (g_count + c_count)
    return tm

def find_motifs(sequence):
    """Find common DNA motifs"""
    motifs = []
    
    # Start codon
    if 'ATG' in sequence:
        motifs.append("ATG (Start codon)")
    
    # Stop codons
    if 'TAA' in sequence:
        motifs.append("TAA (Stop codon)")
    if 'TAG' in sequence:
        motifs.append("TAG (Stop codon)")
    if 'TGA' in sequence:
        motifs.append("TGA (Stop codon)")
    
    # TATA box (common promoter element)
    if 'TATAAA' in sequence or 'TATAAT' in sequence:
        motifs.append("TATA box (Promoter element)")
    
    # CpG islands (CG dinucleotides)
    cg_count = sequence.count('CG')
    if cg_count > 0:
        motifs.append(f"CpG sites: {cg_count} (Gene regulation)")
    
    return motifs

def check_repeats(sequence):
    """Check for repetitive sequences"""
    repeats = []
    
    # Check for homopolymers (runs of same base)
    for base in 'ACGT':
        for length in range(5, 10):
            repeat = base * length
            if repeat in sequence:
                repeats.append(f"{repeat} (Homopolymer)")
    
    # Check for simple tandem repeats
    for length in range(2, 6):
        for i in range(len(sequence) - length * 2):
            pattern = sequence[i:i+length]
            if sequence[i+length:i+length*2] == pattern:
                repeats.append(f"{pattern} (Tandem repeat)")
    
    return repeats[:5]  # Limit to first 5

def get_organism_match(gc_percent):
    """Suggest organisms with similar GC content"""
    organisms = []
    
    if 38 <= gc_percent <= 42:
        organisms.append("Human (40-42%)")
    if 48 <= gc_percent <= 52:
        organisms.append("E. coli (50%)")
    if 35 <= gc_percent <= 40:
        organisms.append("Yeast (38%)")
    if 60 <= gc_percent <= 70:
        organisms.append("Streptomyces (65-70%)")
    if 30 <= gc_percent <= 35:
        organisms.append("Plasmodium (20-30%)")
    
    return organisms if organisms else ["No close organism match"]

# ============================================================================
# UI FUNCTIONS
# ============================================================================

def clear_screen():
    print("\n" * 2)

def print_banner():
    print("="*70)
    print("🧬 EVO2 DNA GENERATOR - ENHANCED ANALYSIS")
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
    """Main DNA generation loop with enhanced analysis"""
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
            
            # Calculate statistics
            gc_count = result.count('G') + result.count('C')
            gc_pct = (gc_count / len(result)) * 100
            
            print(f"\n✓ Generated in {elapsed:.2f}s ({length/elapsed:.1f} tokens/s)")
            
            # Display results
            print("\n" + "="*70)
            print("📋 SEQUENCE RESULTS")
            print("="*70)
            print(f"Input:  {sequence}")
            print(f"Output: {result}")
            
            # Basic Statistics
            print("\n" + "="*70)
            print("📊 BASIC STATISTICS")
            print("="*70)
            print(f"  Length: {len(result)} bp (base pairs)")
            print(f"  A: {result.count('A'):3d} ({result.count('A')/len(result)*100:5.1f}%)  - Adenine")
            print(f"  C: {result.count('C'):3d} ({result.count('C')/len(result)*100:5.1f}%)  - Cytosine")
            print(f"  G: {result.count('G'):3d} ({result.count('G')/len(result)*100:5.1f}%)  - Guanine")
            print(f"  T: {result.count('T'):3d} ({result.count('T')/len(result)*100:5.1f}%)  - Thymine")
            
            # GC Content Analysis
            print("\n" + "="*70)
            print("🧪 GC CONTENT ANALYSIS")
            print("="*70)
            gc_analysis, emoji = analyze_gc_content(gc_pct)
            print(f"  GC%: {gc_pct:.1f}% {emoji}")
            print(f"  Classification: {gc_analysis}")
            
            # Melting temperature
            tm = calculate_melting_temp(result)
            print(f"\n  Melting Temp (Tm): ~{tm}°C")
            print(f"  (Temperature at which 50% of DNA is denatured)")
            
            # Organism matches
            print(f"\n  Similar organisms:")
            for org in get_organism_match(gc_pct):
                print(f"    • {org}")
            
            # DNA Features
            print("\n" + "="*70)
            print("🔍 DNA FEATURES & MOTIFS")
            print("="*70)
            
            motifs = find_motifs(result)
            if motifs:
                print("  Found motifs:")
                for motif in motifs:
                    print(f"    • {motif}")
            else:
                print("  No common motifs found")
            
            repeats = check_repeats(result)
            if repeats:
                print(f"\n  Repetitive elements:")
                for repeat in repeats:
                    print(f"    • {repeat}")
            else:
                print(f"\n  No significant repeats detected")
            
            # Biological Insights
            print("\n" + "="*70)
            print("💡 BIOLOGICAL INSIGHTS")
            print("="*70)
            
            if gc_pct > 60:
                print("  • High GC content → Very stable DNA")
                print("  • Resistant to heat denaturation")
                print("  • May require higher PCR annealing temperatures")
            elif gc_pct < 40:
                print("  • Low GC content → Less stable DNA")
                print("  • Easier to denature")
                print("  • May be AT-rich promoter regions")
            else:
                print("  • Moderate GC content → Typical coding region")
                print("  • Balanced stability")
            
            # AT/GC ratio
            at_count = result.count('A') + result.count('T')
            at_gc_ratio = at_count / gc_count if gc_count > 0 else 0
            print(f"\n  AT/GC Ratio: {at_gc_ratio:.2f}")
            if at_gc_ratio > 1.5:
                print("    → AT-rich (promoter/regulatory regions?)")
            elif at_gc_ratio < 0.7:
                print("    → GC-rich (coding regions?)")
            
            # Save option
            print("\n" + "="*70)
            save = input("💾 Save detailed report? (y/n): ").strip().lower()
            if save == 'y':
                filename = input("Filename (default: dna_report.txt): ").strip()
                if not filename:
                    filename = "dna_report.txt"
                
                with open(filename, 'w') as f:
                    f.write("="*70 + "\n")
                    f.write("EVO2 DNA GENERATION REPORT\n")
                    f.write("="*70 + "\n\n")
                    f.write(f"Input: {sequence}\n")
                    f.write(f"Length: {length} tokens\n")
                    f.write(f"Generation time: {elapsed:.2f}s\n\n")
                    f.write(f"Output Sequence:\n{result}\n\n")
                    f.write("="*70 + "\n")
                    f.write("STATISTICS\n")
                    f.write("="*70 + "\n")
                    f.write(f"Length: {len(result)} bp\n")
                    f.write(f"GC Content: {gc_pct:.1f}%\n")
                    f.write(f"Classification: {gc_analysis}\n")
                    f.write(f"Melting Temperature: ~{tm}°C\n\n")
                    f.write(f"Base Composition:\n")
                    f.write(f"  A: {result.count('A')} ({result.count('A')/len(result)*100:.1f}%)\n")
                    f.write(f"  C: {result.count('C')} ({result.count('C')/len(result)*100:.1f}%)\n")
                    f.write(f"  G: {result.count('G')} ({result.count('G')/len(result)*100:.1f}%)\n")
                    f.write(f"  T: {result.count('T')} ({result.count('T')/len(result)*100:.1f}%)\n\n")
                    if motifs:
                        f.write("Motifs Found:\n")
                        for motif in motifs:
                            f.write(f"  • {motif}\n")
                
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
                current_model = None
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
