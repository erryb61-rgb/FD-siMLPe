# Full FD versus bone-chain control correction
Two sequential fresh seed888 runs, 35000 updates each. All original FD losses, damping, potential, integration and fixed-length reconstruction retained.
Chain correction: shared 60->32->30 MLP on five historical frames of own and valid neighboring bone directions/angular increments. Output is 10 future angular-acceleration corrections. Final layer zero-initialized. Added 2942 parameters. No XYZ bypass.
Identical original-layer initialization and RNG stream. Same environment, batch32 x8, S11 selection, S5 reporting. Each trial is archived with all Python source, hashes, source snapshot, checkpoints and logs. Failure stops queue; no additional automatic experiments.
This round does not add direction loss, change control units, or implement rollout training. Gradient diagnostics are observational, not a claim of proven scale failure.
