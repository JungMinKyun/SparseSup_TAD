"""Shared compute/optimization protocol for all five sparse adaptations.

This is an explicit fresh-AdamW Stage3 protocol, not a reproduction of original
paper schedules or the legacy NPL fixed-restored-optimizer experiment.
"""
generator_epochs = 20
apl_calibration_epochs = 5
icd_steps = 200
icd_references_per_class = 8
aux_batch_per_gpu = 4
aux_lr = 1e-3
joint_epochs = 5
batch_per_gpu = 4  # per branch; global batch = this * WORLD_SIZE
joint_lr = 1e-4
weight_decay = .05
pseudo_weight = 1.
ema_decay = .999
clip_grad = 1.
refine_warmup = 2
renew_every = 1
mask_alpha = .1
thresholds = [.05, .10, .15, .20, .25, .30, .40, .50]
max_candidates = 1000
max_pseudo = 100
pre_score = .001
confidence = .15
density = .05
npl_n_pos = 15
apl_tau_neg = .15
apl_tau_icd = .3
apl_promote_icd = .7
gt_tiou = .3
gt_ioa = .5
log_interval = 100
