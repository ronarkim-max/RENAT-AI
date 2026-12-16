# LCE shared host: geometry inputs (Table, 2026-12-16, V2-IMPL-94)

Table's copy of `contracts/lce-01/tools/modhost.py` now passes a `geometry.mesh` **input** to a Python module as
`{vertices, faces}` arrays. Before, every input went through `np.asarray(v, dtype=float)`, so a module could output
a mesh but never receive one.

The change is a new `_input()` in front of `_arr()`. Nothing else changes. The file is re-listed in Table's
`SHA256SUMS`.

For RENAT AI's copy (UPSTREAM.json comparison):
- the same 8 lines;
- or report a reason to keep them apart.

Found by integrating manifold3d (exact mesh booleans) through LCE: Table commit `6696c83`.

Also new on Table's side, relevant to modules the AI writes:
- **`dependencies.lock` is honoured** (V2-IMPL-91). Packages are resolved at proposal time, wheels only, licences
  read from each package; the folder is mounted read-only at `/deps`. The module adds it to `sys.path` itself,
  because the host runs `-I`.
- **`surface.json` (catalog `renat.panels/0.1`: plane, xy, macro)** gives a module purpose-made controls
  (V2-IMPL-92).
