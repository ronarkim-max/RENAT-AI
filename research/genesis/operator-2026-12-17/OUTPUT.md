# Output check before execution
Motion-only diagnostics omit output mapping. Fresh 96 laws, 12 gestures,
600 ticks, exact Genesis output. Evaluate two preselected scalar control
envelopes. Report informative counts (cost span >1e-4), normalized regret,
1% failures (normalized regret >.01), and exact wins. Compare stride 4,
stride 8, and stride 4 with fallback to exact when stride 8 disagrees
or stride 4 margin below 5% of span. Fallback per law, union across briefs.
Numerical overflow always falls back. No locked task or real media claim.
Report actual wall time. This separate known-law baseline cannot access
unknown devices. Include blind stability counterexample and synthetic
state-only diagnosis.
