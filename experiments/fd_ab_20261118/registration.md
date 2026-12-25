# A/B independent parallel trials — 2026-11-18
Both full FD; seed/init/data/augmentation 304; 35000 updates; batch32 accumulation8; original LR and losses. S11 every5000; no S5 selection.
A: 17-node fixed normalized skeleton adjacency, one residual GCN, 16 channels; B: temporal depthwise kernel3 plus pointwise projection.
Both: additive fusion of DCT(auxiliary time features) with original FC(DCT(features)); hidden66 and 48-layer backbone unchanged.
Shared base initialization preserved using fork_rng for auxiliary construction. Nonzero small auxiliary output initialization. Source copies, hashes, configs, RNG, training/validation logs and all 5000-update checkpoints retained.
Data fps25 (omega*0.04). These runs are candidates, not evidence of improvement. Second seeds and formal S5 require subsequent stage decisions.
