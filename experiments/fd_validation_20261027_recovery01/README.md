# FD-siMLPe isolated validation

Original source and results are read-only references. Each trial/workspace contains its own executable Python source, config, checkpoint output and training source snapshot. code_manifest.json pins all copied Python files, including dataset and scoring utilities. Dataset files are shared read-only via an absolute data_root.

1. extend50k: continue original full/35k to 50k with Adam, RNG, sampler and previous best restored; LR stays 1e-5. Starting 35k checkpoint remains eligible for S11 selection.
2. free_control35k: fresh seed888, same 35k settings, only remove damping/potential effects; keep the original head allocation.
3. omega_history35k: fresh seed888, full dynamics plus shared per-bone 30->16->3 history correction, zero output initialization, tangent projection, last five direction/angular-increment frames. No extra supervision; 547 additional parameters.

All use batch32 x accumulation8, 50->10 training, 25-frame evaluation, original split and legacy32_fill scoring. Each completed trial selects its checkpoint using S11 before S5 reporting. Full/35k is the controlled reference. The pure MLP image supplies four historical numbers only, not a matched current-run checkpoint.

Only the above three trials are scheduled. No automatic additional trials, rollout-training change or baseline training. On any failure the queue stops without a retry. supervisor.json and logs record process identities. The original_hashes.json is rechecked before/after the queue. Training can take roughly 35 hours total at the previous full-model speed; this is an estimate.

Recovery attempt: previous attempt preserved at D:\siMLPe1\experiments\fd_validation_20261027_090624. Resume from saved 35000; unsaved 35001-36800 updates are replayed.
