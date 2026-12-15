# Figure 5 simulated-prediction notes

- Source: `results/icl_hybrid_v4/evaluation_locked_v1/metrics.json`; checkpoint SHA-256 `9ebb313c9e6d3d15d48e705bd7d5541af5931b27ab8e9174f75b09be2310a7eb`.
- The 20 evaluation draws and their weather are disjoint from training and validation but come from the same partly data-constrained generator. They are not measured cultivars or facilities.
- Panel a reports 5,120 one-step transitions and 340 frozen-context 15-step rollout origins. Panel b reports all four state channels at both horizons.
- The complete 960-pair simulator-only nearby-action audit is retained as Supplementary Figure S1 and in `fig05_synthetic_action_response.csv`. Its aggregate error changes by only +0.18%, while the action channels are mixed; this prevents a state-accuracy result from being re-described as uniform derivative-accuracy evidence.
- Koidra provides no counterfactual action-response outcomes and is not pooled with this figure.
- Calibration fingerprint: `408a4870dd1d789e06d420257661584ab92791976ceff01fa82c25d82f7727bc`.
