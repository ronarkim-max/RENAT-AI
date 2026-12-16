# Table contract changes for RENAT AI (12-16, Table `claude/v2-p0-03`)

This note is for the AI team. Table is the reference; see `docs/AGENT_API.md` and `docs/DECISIONS.md` V2-IMPL-91…104 there.

- **Module dependencies.** `module.json` `dependencies.lock` is honoured. Table resolves wheels only, reads their licences (copyleft refused), and mounts them read-only at `/deps`. The module adds `/deps` to `sys.path` itself.
- **Panels** (`surface.json`, catalog `renat.panels/0.1`): `plane`, `xy`, `macro`, and `widget`.
  - A widget is a sealed `.html` file of up to 1 MB with fields `binds`, optional `reads` (its own signal outputs) and optional `sdk: "mcp-apps"`.
- **Views speak MCP Apps** (`io.modelcontextprotocol/ui`, 2026-01-26).
  - The node is the "tool". The page receives `tool-result` with `structuredContent {params: {id: {value, min, max, label, protected}}, outputs?}`.
  - It changes values with `tools/call set_params {values}`.
  - Rules: the person's hand must be in the frame (focus), parameters must be declared and numeric, values are clamped and must not be protected, and writes are coalesced at 150 ms.
  - With `sdk: "mcp-apps"`, Table inlines the official SDK as `window.McpApps`.
- **Safety.** Pages run sandboxed with an opaque origin and CSP `default-src 'none'`. WebRTC is removed and DNS prefetch is off. A page that navigates its frame is stopped for the session. The workspace window has no outside network.
- **Capability report.** `GET /api/capabilities/report` groups by origin: proposed, validated, tried and applied counts, failure causes, and times. Use `ai:renat…` for what RENAT AI itself makes. Origins are claims (shared token).
- **Measuring model-written views.** Table's `scripts/verify-generated-views.py <dir> --origin ai:renat [--sdk]` gives per-page facts and `feedback` sentences. `genesis/view_maker.py --feedback` uses them. Results are in `research/table/view-maker-2026-12-16/`.
- **Observed on the PC:** the T3v3 adapter failed to load in the GPU build of llama-server ("LoRA tensor blk.0.attn_gate.weight does not exist in base model"), while the same files loaded in the CPU run earlier the same evening. The view runs used the base model without the adapter. Worth checking which base the adapter was trained against.
