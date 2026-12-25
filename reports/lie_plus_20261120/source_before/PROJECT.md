# Project status: FD-siMLPe H36M

The current authorized scope is implementing and checking scheme-three FD-siMLPe on Human3.6M only. Formal training requires the user's next confirmation after reviewing the implementation/checks.

Implemented in independent `exps/fd_simlpe_h36m`, `lib/geometry`, `lib/models`, `lib/losses`, and `lib/datasets/fd_h36m.py`. The pure siMLPe files and existing experiment artifacts remain untouched. New code resolves the renamed project path and uses the existing real `data/h3.6m` directory, bypassing the broken `data/h36m` junction.

Implemented modes: baseline, geometry, lie, constant, free_control, damping, potential, full. Default comparison uses 50->10, rolling 25, 48 blocks, microbatch32 x accumulation8, 35000 Adam updates, S11 selection and S5 reporting. Thirty-three JSONs are candidate configurations, not executed experiments.

Evidence: `runs/fd_checks/unit_tests.log`, `preflight.json`, `data_check.json`. No trained FD-siMLPe checkpoints or trained test MPJPE exist yet. Temporary synthetic checkpoint tests do not constitute H36M training.

Detailed interfaces, mathematics, protocol limitations, implementation differences and root-relative commands: `docs/fd_simlpe.md`.
