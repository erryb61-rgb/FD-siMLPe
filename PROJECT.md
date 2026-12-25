# Project status: Lie-plus implementation (2026-11-20)

Current work implements the requested Wide + interleaved edge GCN + cumulative Kinematic-Lie + MultiHyp network. Original siMLPe and existing Lie behavior remain available. Formal training was explicitly authorized by the user on 2026-11-20. The serial two-seed screening queue is now authorized; S5 remains deferred until design freeze.

Implemented: mode lie_plus; 200 = 17*11 + 13 grouped/global channels, frontend 6->12 edge features, 48 temporal blocks each followed by a masked edge mixer, four independent small-initialized heads, per-example trajectory WTA, mean XYZ evaluation, time-resolved variance. Default velocity loss uses the mean; control regularizers use the position winner. See docs/lie_plus.md for documented specification conflicts and resolutions.

Verified: 22 tests including full-depth CPU/CUDA gradients, geometry, WTA, mask isolation, baseline compatibility, rollout and optimizer resume. Existing Lie seed304 S11 checkpoint re-evaluated; evidence in reports/lie_plus_20261120. Existing experiment folders contain historical training artifacts; the previous status claiming no checkpoints existed was outdated.

Not executed: new-model formal training, three-seed ablations, S5 evaluation or performance claims. Forty-two configurations are candidates, not experiment results. Original S1/S6/S7/S8/S9 training, S11 selection and frozen S5 protocol retained. Data and checkpoint paths remain configurable.

Documentation: docs/fd_simlpe.md (old FD model), docs/lie_plus.md (new model). Pre-edit copies are retained in reports/lie_plus_20261120/source_before. This directory is not a Git checkout; no commit was created.


2026-11-22: User authorized new tuning protocol including per-job S5 tests. Old queue remains stopped. D1/D2/T4 completed; 8-worker T3/multiseed batch started. See reports/tune_20261122/execution.md. Final training results pending.
