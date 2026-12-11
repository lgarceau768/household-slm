"""Encoder classifier arm for categorization: a small fine-tuned encoder (ModernBERT-base) run locally.

text.py holds the pure input/label code; train.py fine-tunes (torch/transformers, the "encoder" uv group);
arm.py is the eval-harness arm (spec `encoder:<model dir>`).
"""
