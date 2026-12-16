"""RENAT pure-PyTorch stand-in for the NATTEN 0.14/0.15 functional API used by allin1 (natten1d/2d qkrpb, av).
Written here (not downloaded); semantics follow NATTEN's window/bias rules (edge windows shift inward, dilation groups).
Validated by scripts/a1/test_natten.py and end-to-end on known beat grids (REV-3)."""
