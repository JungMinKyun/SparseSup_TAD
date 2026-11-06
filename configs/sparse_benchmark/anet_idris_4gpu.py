"""IDRIS H100: four ranks, global batch 32 per branch, five Stage3 epochs."""
_base_ = ['anet.py']

batch_per_gpu = 8
aux_batch_per_gpu = 8
joint_epochs = 5
