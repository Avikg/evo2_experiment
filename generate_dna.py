"""Simple DNA generation script"""
import sys
import torch
import torch.nn

# Import the mock setup
exec(open('fix_and_test4.py').read().split('# Now import and test evo2')[0])

from evo2 import Evo2

model = Evo2('evo2_1b_base')

# Your sequence
sequence = input("Enter DNA sequence: ")
length = int(input("How many tokens to generate? "))

output = model.generate(
    prompt_seqs=[sequence],
    n_tokens=length,
    temperature=1.0,
    top_k=4
)

print(f"\nGenerated: {output.sequences[0]}")
