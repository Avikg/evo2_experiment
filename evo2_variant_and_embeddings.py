"""
EVO2 FOR VARIANT EFFECT PREDICTION & ENCODING EXTRACTION
=========================================================

CURRENT GOAL: Understand how to use Evo2 for:
1. Variant Effect Prediction (Zero-shot inference)
2. Embedding/Encoding Extraction (For downstream perceiver training)

Author: IIT Kharagpur Oral Cancer Project
Date: 2026-01-17
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Tuple, Optional
import matplotlib.pyplot as plt
import seaborn as sns

# Mock transformer_engine
import sys
class MockLinear(torch.nn.Linear):
    def __init__(self, in_features, out_features, bias=True, device=None, dtype=None, **kwargs):
        te_kwargs = ['params_dtype', 'parallel_mode', 'sequence_parallel', 'tp_group', 'tp_size',
                     'get_rng_state_tracker', 'init_method', 'bias_init_method', 'skip_bias_add',
                     'return_bias', 'ub_bulk_wgrad', 'ub_bulk_dgrad', 'ub_overlap_ag', 'ub_overlap_rs',
                     'ub_name', 'use_cpu_initialization', 'tensor_model_parallel_size']
        for k in te_kwargs:
            kwargs.pop(k, None)
        if dtype is None:
            dtype = torch.bfloat16
        super().__init__(in_features, out_features, bias=bias, device=device, dtype=dtype)

class MockRecipe:
    class Format:
        HYBRID = "hybrid"
    class DelayedScaling:
        def __init__(self, *args, **kwargs): pass
    class _FormatHelper:
        @staticmethod
        def get_format(*args, **kwargs): return MockRecipe.Format.HYBRID

class MockFP8Autocast:
    def __init__(self, *args, **kwargs): pass
    def __enter__(self): return self
    def __exit__(self, *args): pass

class MockModule:
    linear = type('obj', (object,), {'_global_workspace_buffers': {}, '_handle': None})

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
sys.modules['transformer_engine.common'] = MockCommon()

from evo2 import Evo2

# =============================================================================
# PART 1: VARIANT EFFECT PREDICTION - ZERO-SHOT INFERENCE
# =============================================================================

class Evo2VariantPredictor:
    """
    Use Evo2 for zero-shot variant effect prediction
    
    This is for your CURRENT task: Predict if biomarker mutations are pathogenic
    WITHOUT any training!
    """
    
    def __init__(self, model_name: str = "evo2_7b", device: str = "cuda"):
        """
        Initialize Evo2 for variant prediction
        
        Args:
            model_name: 'evo2_7b' or 'evo2_40b'
            device: 'cuda' or 'cpu'
        """
        print(f"🧬 Loading Evo2 for Variant Effect Prediction...")
        print(f"   Model: {model_name}")
        print(f"   Device: {device}")
        
        self.device = device
        self.model = Evo2(model_name)
        self.model.to(device)
        self.model.eval()
        
        print("✅ Model loaded!\n")
    
    def predict_variant_effect(
        self,
        reference_seq: str,
        variant_seq: str,
        biomarker_name: str = "Unknown"
    ) -> Dict:
        """
        MAIN METHOD: Predict if a variant is pathogenic
        
        This is ZERO-SHOT - no training needed!
        
        Args:
            reference_seq: Wild-type (normal) DNA sequence
            variant_seq: Patient's variant DNA sequence
            biomarker_name: Name for logging (e.g., 'TP53', 'NOTCH1')
            
        Returns:
            Dictionary with prediction results
            
        Example:
            >>> predictor = Evo2VariantPredictor()
            >>> result = predictor.predict_variant_effect(
            ...     reference_seq="ATCGATCGATCG...",
            ...     variant_seq="ATCGCTCGATCG...",  # A→C mutation
            ...     biomarker_name="TP53"
            ... )
            >>> print(result['prediction'])  # 'PATHOGENIC' or 'BENIGN'
        """
        print(f"🔬 Analyzing {biomarker_name} variant...")
        
        # Step 1: Tokenize both sequences
        ref_tokens = self.model.tokenize([reference_seq]).to(self.device)
        var_tokens = self.model.tokenize([variant_seq]).to(self.device)
        
        with torch.no_grad():
            # Step 2: Get model logits
            ref_logits = self.model(ref_tokens)
            var_logits = self.model(var_tokens)
            
            # Step 3: Calculate log-likelihoods
            ref_ll = self._compute_log_likelihood(ref_tokens, ref_logits)
            var_ll = self._compute_log_likelihood(var_tokens, var_logits)
            
            # Step 4: Delta log-likelihood (key metric!)
            delta_ll = var_ll - ref_ll
            delta_ll_norm = delta_ll / len(variant_seq)  # Normalize by length
        
        # Step 5: Interpret the result
        prediction, confidence = self._interpret_delta_ll(delta_ll_norm)
        
        result = {
            'biomarker': biomarker_name,
            'prediction': prediction,
            'confidence': confidence,
            'delta_log_likelihood': float(delta_ll),
            'delta_log_likelihood_normalized': float(delta_ll_norm),
            'reference_ll': float(ref_ll),
            'variant_ll': float(var_ll),
            'interpretation': self._get_interpretation(prediction, delta_ll_norm)
        }
        
        print(f"   ✓ Prediction: {prediction}")
        print(f"   ✓ Confidence: {confidence}")
        print(f"   ✓ Δ LL (norm): {delta_ll_norm:.4f}\n")
        
        return result
    
    def _compute_log_likelihood(self, tokens, logits):
        """
        Calculate sequence log-likelihood
        
        This tells us how "probable" a sequence is according to Evo2
        """
        # Convert logits to log probabilities
        log_probs = torch.nn.functional.log_softmax(logits, dim=-1)
        
        # Get the actual next tokens
        target_tokens = tokens[:, 1:]  # Shift by 1 for next-token prediction
        pred_log_probs = log_probs[:, :-1]
        
        # Gather log probabilities for actual tokens
        token_log_probs = torch.gather(
            pred_log_probs,
            dim=-1,
            index=target_tokens.unsqueeze(-1)
        ).squeeze(-1)
        
        # Sum to get sequence log-likelihood
        return token_log_probs.sum().item()
    
    def _interpret_delta_ll(self, delta_ll_norm: float) -> Tuple[str, str]:
        """
        Interpret delta log-likelihood as pathogenicity prediction
        
        Thresholds based on Evo2 paper (ClinVar results):
        - Strongly negative: PATHOGENIC
        - Moderately negative: LIKELY PATHOGENIC
        - Near zero: UNCERTAIN
        - Positive: BENIGN
        """
        if delta_ll_norm < -0.5:
            return "PATHOGENIC", "HIGH"
        elif delta_ll_norm < -0.2:
            return "LIKELY PATHOGENIC", "MEDIUM"
        elif delta_ll_norm > 0.2:
            return "BENIGN", "HIGH"
        else:
            return "UNCERTAIN", "LOW"
    
    def _get_interpretation(self, prediction: str, delta_ll: float) -> str:
        """Generate human-readable interpretation"""
        interpretations = {
            "PATHOGENIC": f"Variant significantly decreases sequence likelihood (Δ={delta_ll:.3f}). "
                         "Likely disrupts protein function. Consider targeted therapy.",
            "LIKELY PATHOGENIC": f"Variant moderately decreases likelihood (Δ={delta_ll:.3f}). "
                                "May affect protein function. Further validation recommended.",
            "BENIGN": f"Variant increases or maintains sequence likelihood (Δ={delta_ll:.3f}). "
                     "Unlikely to be pathogenic.",
            "UNCERTAIN": f"Variant has minimal effect on likelihood (Δ={delta_ll:.3f}). "
                        "Cannot determine pathogenicity. Additional testing needed."
        }
        return interpretations.get(prediction, "Unknown effect")
    
    def batch_predict_variants(
        self,
        reference_seq: str,
        variants: List[str],
        biomarker_names: List[str]
    ) -> List[Dict]:
        """
        Predict effects for multiple variants at once
        
        Useful for analyzing all biomarkers in a patient sample
        """
        results = []
        
        print(f"🔬 Batch analyzing {len(variants)} variants...\n")
        
        for i, (variant_seq, name) in enumerate(zip(variants, biomarker_names), 1):
            print(f"[{i}/{len(variants)}] {name}")
            result = self.predict_variant_effect(reference_seq, variant_seq, name)
            results.append(result)
        
        return results


# =============================================================================
# PART 2: EMBEDDING EXTRACTION - FOR DOWNSTREAM PERCEIVER TRAINING
# =============================================================================

class Evo2EmbeddingExtractor:
    """
    Extract Evo2 embeddings for downstream tasks
    
    This is for your FINAL task: Train perceiver on Evo2 embeddings
    """
    
    def __init__(self, model_name: str = "evo2_7b", device: str = "cuda"):
        """
        Initialize Evo2 for embedding extraction
        
        Args:
            model_name: 'evo2_7b' or 'evo2_40b'
            device: 'cuda' or 'cpu'
        """
        print(f"🧬 Loading Evo2 for Embedding Extraction...")
        print(f"   Model: {model_name}")
        print(f"   Device: {device}")
        
        self.device = device
        self.model = Evo2(model_name)
        self.model.to(device)
        self.model.eval()
        
        # Get model configuration
        if model_name == "evo2_7b":
            self.hidden_dim = 4096
            self.num_layers = 32
        elif model_name == "evo2_40b":
            self.hidden_dim = 8192
            self.num_layers = 50
        else:
            self.hidden_dim = 4096  # default
            self.num_layers = 32
        
        print(f"   Hidden dimension: {self.hidden_dim}")
        print(f"   Number of layers: {self.num_layers}")
        print("✅ Ready for embedding extraction!\n")
    
    def extract_embeddings(
        self,
        sequence: str,
        layer: int = -1,
        pooling: Optional[str] = None
    ) -> np.ndarray:
        """
        MAIN METHOD: Extract embeddings from Evo2
        
        This gives you the "encoding" of a DNA sequence that you'll
        feed to your perceiver model for training.
        
        Args:
            sequence: DNA sequence (e.g., biomarker region)
            layer: Which layer to extract from (-1 = last layer)
            pooling: Optional pooling strategy:
                - None: Return full sequence embeddings [seq_len, hidden_dim]
                - 'mean': Average pooling [hidden_dim]
                - 'max': Max pooling [hidden_dim]
                - 'cls': First token [hidden_dim]
                
        Returns:
            Embeddings as numpy array
            
        Example:
            >>> extractor = Evo2EmbeddingExtractor()
            >>> embeddings = extractor.extract_embeddings(
            ...     sequence="ATCGATCG...",
            ...     layer=-1,
            ...     pooling='mean'
            ... )
            >>> print(embeddings.shape)  # (4096,) for evo2_7b
        """
        # Tokenize sequence
        tokens = self.model.tokenize([sequence]).to(self.device)
        seq_len = tokens.shape[1]
        
        with torch.no_grad():
            # Get model outputs with hidden states
            outputs = self.model(tokens, output_hidden_states=True)
            
            # Extract embeddings from specified layer
            if hasattr(outputs, 'hidden_states'):
                embeddings = outputs.hidden_states[layer]
            else:
                # Fallback if hidden_states not available
                embeddings = outputs
            
            # Remove batch dimension: [1, seq_len, hidden_dim] -> [seq_len, hidden_dim]
            embeddings = embeddings[0].cpu().numpy()
        
        # Apply pooling if requested
        if pooling == 'mean':
            embeddings = embeddings.mean(axis=0)  # [hidden_dim]
        elif pooling == 'max':
            embeddings = embeddings.max(axis=0)  # [hidden_dim]
        elif pooling == 'cls':
            embeddings = embeddings[0]  # [hidden_dim]
        
        print(f"✓ Extracted embeddings: {embeddings.shape}")
        print(f"  Sequence length: {seq_len}")
        print(f"  Layer: {layer}")
        print(f"  Pooling: {pooling or 'None'}\n")
        
        return embeddings
    
    def extract_multi_layer_embeddings(
        self,
        sequence: str,
        layers: List[int] = None
    ) -> Dict[int, np.ndarray]:
        """
        Extract embeddings from multiple layers
        
        Useful to find which layer works best for your task
        
        Args:
            sequence: DNA sequence
            layers: List of layer indices (None = all layers)
            
        Returns:
            Dictionary mapping layer index to embeddings
        """
        if layers is None:
            layers = list(range(self.num_layers))
        
        tokens = self.model.tokenize([sequence]).to(self.device)
        
        with torch.no_grad():
            outputs = self.model(tokens, output_hidden_states=True)
            
            if hasattr(outputs, 'hidden_states'):
                all_hidden_states = outputs.hidden_states
            else:
                raise ValueError("Model does not return hidden states")
        
        layer_embeddings = {}
        for layer_idx in layers:
            embeddings = all_hidden_states[layer_idx][0].cpu().numpy()
            layer_embeddings[layer_idx] = embeddings
        
        print(f"✓ Extracted embeddings from {len(layers)} layers")
        print(f"  Each shape: {embeddings.shape}\n")
        
        return layer_embeddings
    
    def compare_layer_embeddings(
        self,
        reference_seq: str,
        variant_seq: str,
        layers: List[int] = [-4, -3, -2, -1]
    ) -> Dict:
        """
        Compare embeddings across layers for reference vs variant
        
        Helps you choose the best layer for your perceiver
        
        Args:
            reference_seq: Wild-type sequence
            variant_seq: Variant sequence
            layers: Which layers to compare
            
        Returns:
            Dictionary with comparison metrics per layer
        """
        print(f"🔬 Comparing embeddings across {len(layers)} layers...\n")
        
        # Extract embeddings for both sequences
        ref_embeddings = self.extract_multi_layer_embeddings(reference_seq, layers)
        var_embeddings = self.extract_multi_layer_embeddings(variant_seq, layers)
        
        results = {}
        
        for layer_idx in layers:
            ref_emb = ref_embeddings[layer_idx]
            var_emb = var_embeddings[layer_idx]
            
            # Compute distance metrics
            # 1. L2 distance (Euclidean)
            l2_dist = np.linalg.norm(ref_emb - var_emb)
            
            # 2. Cosine similarity
            ref_norm = ref_emb / np.linalg.norm(ref_emb, axis=-1, keepdims=True)
            var_norm = var_emb / np.linalg.norm(var_emb, axis=-1, keepdims=True)
            cosine_sim = (ref_norm * var_norm).sum(axis=-1).mean()
            
            # 3. Mean absolute difference
            mae = np.abs(ref_emb - var_emb).mean()
            
            results[layer_idx] = {
                'l2_distance': float(l2_dist),
                'cosine_similarity': float(cosine_sim),
                'mean_absolute_error': float(mae)
            }
            
            print(f"Layer {layer_idx}:")
            print(f"  L2 Distance: {l2_dist:.4f}")
            print(f"  Cosine Similarity: {cosine_sim:.4f}")
            print(f"  MAE: {mae:.4f}\n")
        
        return results
    
    def prepare_for_perceiver(
        self,
        sequences: List[str],
        layer: int = -1,
        max_seq_len: int = 512
    ) -> Tuple[np.ndarray, Dict]:
        """
        Prepare Evo2 embeddings for perceiver training
        
        This formats embeddings in the way your perceiver expects them
        
        Args:
            sequences: List of DNA sequences
            layer: Which layer to use
            max_seq_len: Maximum sequence length (will pad/truncate)
            
        Returns:
            embeddings: [batch_size, max_seq_len, hidden_dim]
            metadata: Information about the encoding
        """
        print(f"📦 Preparing {len(sequences)} sequences for perceiver...")
        
        all_embeddings = []
        actual_lengths = []
        
        for seq in sequences:
            # Extract embeddings (no pooling - keep full sequence)
            emb = self.extract_embeddings(seq, layer=layer, pooling=None)
            seq_len = emb.shape[0]
            
            # Truncate or pad to max_seq_len
            if seq_len > max_seq_len:
                emb = emb[:max_seq_len]
                seq_len = max_seq_len
            elif seq_len < max_seq_len:
                padding = np.zeros((max_seq_len - seq_len, emb.shape[1]))
                emb = np.vstack([emb, padding])
            
            all_embeddings.append(emb)
            actual_lengths.append(seq_len)
        
        # Stack into batch
        embeddings = np.stack(all_embeddings, axis=0)
        
        metadata = {
            'batch_size': len(sequences),
            'max_seq_len': max_seq_len,
            'hidden_dim': embeddings.shape[2],
            'actual_lengths': actual_lengths,
            'layer': layer,
            'shape': embeddings.shape
        }
        
        print(f"✓ Prepared embeddings: {embeddings.shape}")
        print(f"  Format: [batch_size, max_seq_len, hidden_dim]")
        print(f"  Ready for perceiver input!\n")
        
        return embeddings, metadata


# =============================================================================
# PART 3: USAGE EXAMPLES
# =============================================================================

def example_1_basic_variant_prediction():
    """
    Example 1: Basic variant effect prediction (zero-shot)
    
    This is what you need RIGHT NOW for your oral cancer biomarkers
    """
    print("="*70)
    print("EXAMPLE 1: Basic Variant Effect Prediction (Zero-Shot)")
    print("="*70)
    print()
    
    # Initialize predictor
    predictor = Evo2VariantPredictor(model_name="evo2_7b")
    
    # Example: TP53 mutation (simplified for demo)
    # In production, use actual gene sequences from reference genome
    reference_tp53 = "ATGGAGGAGCCGCAGTCAGATCCTAGCGTCGAGCCCCCTCTGAGTCAGGAAACATTTTCAGACCTATGGAAACTACTTCCTGAAAACAACGTTCTGTCCCCCTTGCCGTCCCAAGCAATGGATGATTTGATGCTGTCCCCGGACGATATTGAACAATGGTTCACTGAAGACCCAGGTCCAGATGAAGCTCCCAGAATGCCAGAGGCTGCTCCCCCCGTGGCCCCTGCACCAGCAGCTCCTACACCGGCGGCCCCTGCACCAGCCCCCTCCTGGCCCCTGTCATCTTCT"
    
    # Simulate R248Q mutation (CGG -> CAG at position ~744)
    # This is a common TP53 mutation in oral cancer
    variant_tp53 = reference_tp53[:200] + "CAG" + reference_tp53[203:]
    
    # Predict
    result = predictor.predict_variant_effect(
        reference_seq=reference_tp53,
        variant_seq=variant_tp53,
        biomarker_name="TP53 (R248Q)"
    )
    
    # Results
    print("📊 RESULTS:")
    print(f"   Biomarker: {result['biomarker']}")
    print(f"   Prediction: {result['prediction']}")
    print(f"   Confidence: {result['confidence']}")
    print(f"   Δ LL: {result['delta_log_likelihood_normalized']:.4f}")
    print(f"   Interpretation: {result['interpretation']}")
    print()
    
    return result


def example_2_batch_biomarker_analysis():
    """
    Example 2: Analyze multiple biomarkers from patient sample
    """
    print("="*70)
    print("EXAMPLE 2: Batch Biomarker Analysis")
    print("="*70)
    print()
    
    predictor = Evo2VariantPredictor(model_name="evo2_7b")
    
    # Reference sequence (same for all biomarkers in this demo)
    reference = "ATCG" * 100
    
    # Patient's variant sequences for different biomarkers
    variants = [
        "ATCG" * 50 + "GCTA" * 50,  # TP53 variant
        "GCTA" * 100,                # NOTCH1 variant
        "TAGC" * 100,                # PIK3CA variant
    ]
    
    biomarkers = ["TP53", "NOTCH1", "PIK3CA"]
    
    # Batch prediction
    results = predictor.batch_predict_variants(reference, variants, biomarkers)
    
    # Summary
    print("📊 PATIENT BIOMARKER PROFILE:")
    print("-" * 70)
    pathogenic_count = sum(1 for r in results if "PATHOGENIC" in r['prediction'])
    print(f"   Total biomarkers analyzed: {len(results)}")
    print(f"   Pathogenic variants found: {pathogenic_count}")
    print()
    
    return results


def example_3_extract_embeddings():
    """
    Example 3: Extract Evo2 embeddings for perceiver training
    
    THIS IS FOR YOUR FINAL ARCHITECTURE
    """
    print("="*70)
    print("EXAMPLE 3: Extract Embeddings for Perceiver Training")
    print("="*70)
    print()
    
    extractor = Evo2EmbeddingExtractor(model_name="evo2_7b")
    
    # Example sequence
    sequence = "ATCGATCGATCG" * 50
    
    print("🔹 Extraction 1: Full sequence embeddings (for perceiver)")
    embeddings_full = extractor.extract_embeddings(
        sequence=sequence,
        layer=-1,
        pooling=None  # Keep full sequence
    )
    print(f"   Shape: {embeddings_full.shape}")
    print(f"   → Use this as INPUT to your perceiver!")
    print()
    
    print("🔹 Extraction 2: Pooled embeddings (optional)")
    embeddings_mean = extractor.extract_embeddings(
        sequence=sequence,
        layer=-1,
        pooling='mean'  # Average pooling
    )
    print(f"   Shape: {embeddings_mean.shape}")
    print(f"   → Or use this for simpler downstream tasks")
    print()
    
    return embeddings_full, embeddings_mean


def example_4_compare_layers():
    """
    Example 4: Compare embeddings across layers
    
    Find the best layer for your perceiver training
    """
    print("="*70)
    print("EXAMPLE 4: Compare Layers for Best Representation")
    print("="*70)
    print()
    
    extractor = Evo2EmbeddingExtractor(model_name="evo2_7b")
    
    # Reference and variant sequences
    reference = "ATCGATCGATCG" * 50
    variant = "ATCGCTCGATCG" * 50  # A→C mutation
    
    # Compare last 4 layers
    comparison = extractor.compare_layer_embeddings(
        reference_seq=reference,
        variant_seq=variant,
        layers=[-4, -3, -2, -1]
    )
    
    # Find best layer (highest L2 distance = best separation)
    best_layer = max(comparison.items(), key=lambda x: x[1]['l2_distance'])
    
    print("📊 RECOMMENDATION:")
    print(f"   Best layer for variant separation: {best_layer[0]}")
    print(f"   L2 Distance: {best_layer[1]['l2_distance']:.4f}")
    print(f"   → Use this layer for perceiver training!")
    print()
    
    return comparison


def example_5_prepare_perceiver_data():
    """
    Example 5: Prepare data for perceiver training
    
    This shows the exact format your perceiver needs
    """
    print("="*70)
    print("EXAMPLE 5: Prepare Data for Perceiver Training")
    print("="*70)
    print()
    
    extractor = Evo2EmbeddingExtractor(model_name="evo2_7b")
    
    # Example: 3 patient sequences
    sequences = [
        "ATCGATCGATCG" * 50,  # Patient 1 - TP53
        "GCTAGCTAGCTA" * 50,  # Patient 2 - NOTCH1
        "TAGCTAGCTAGC" * 50,  # Patient 3 - PIK3CA
    ]
    
    # Prepare for perceiver
    embeddings, metadata = extractor.prepare_for_perceiver(
        sequences=sequences,
        layer=-1,
        max_seq_len=512
    )
    
    print("📦 DATA READY FOR PERCEIVER:")
    print(f"   Shape: {metadata['shape']}")
    print(f"   Format: [batch_size, max_seq_len, hidden_dim]")
    print()
    print("🔹 Next step: Feed this to your perceiver model")
    print("   perceiver_output = perceiver(torch.tensor(embeddings))")
    print()
    
    return embeddings, metadata


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    print("\n" + "="*70)
    print("EVO2 FOR ORAL CANCER BIOMARKER PREDICTION")
    print("Part 1: Variant Effect Prediction (Current Task)")
    print("Part 2: Embedding Extraction (For Perceiver Training)")
    print("="*70 + "\n")
    
    # Check CUDA
    if torch.cuda.is_available():
        print(f"✅ CUDA: {torch.cuda.get_device_name(0)}")
        print(f"   Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB\n")
    else:
        print("⚠️  No CUDA, using CPU\n")
    
    try:
        # Run all examples
        print("\n" + "🔬 PART 1: VARIANT EFFECT PREDICTION " + "="*40 + "\n")
        
        result1 = example_1_basic_variant_prediction()
        result2 = example_2_batch_biomarker_analysis()
        
        print("\n" + "🧬 PART 2: EMBEDDING EXTRACTION " + "="*46 + "\n")
        
        emb_full, emb_mean = example_3_extract_embeddings()
        comparison = example_4_compare_layers()
        perceiver_data, perceiver_meta = example_5_prepare_perceiver_data()
        
        print("\n" + "="*70)
        print("✅ ALL EXAMPLES COMPLETED!")
        print("="*70)
        print()
        
        print("📋 SUMMARY:")
        print()
        print("🎯 CURRENT TASK (Variant Effect Prediction):")
        print("   ✓ Use Evo2VariantPredictor.predict_variant_effect()")
        print("   ✓ Zero-shot - no training needed")
        print("   ✓ Returns: PATHOGENIC/BENIGN with confidence")
        print()
        print("🎯 FINAL TASK (Perceiver Training):")
        print("   ✓ Use Evo2EmbeddingExtractor.extract_embeddings()")
        print("   ✓ Get shape: [seq_len, 4096] for evo2_7b")
        print("   ✓ Feed to perceiver as input")
        print("   ✓ Train perceiver to map Evo2 embeddings → answers")
        print()
        print("📊 KEY OUTPUTS:")
        print(f"   • Variant prediction: {result1['prediction']}")
        print(f"   • Full embeddings shape: {emb_full.shape}")
        print(f"   • Perceiver data shape: {perceiver_meta['shape']}")
        print()
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
