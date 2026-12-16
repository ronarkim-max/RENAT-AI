# RENAT AI writes controls for a Table module (12-16): first measurement

**What was asked of the model.** The local base model (the external 4B, quantized, **no RENAT adapter**) was asked to write one self-contained HTML page for each of three wishes, two pages per wish. Each page had to control a Table module (a sine wavefolder: `drive` 0–20, `mix` 0–1) through MCP Apps: JSON-RPC over postMessage. The prompt (`genesis/view_maker.py`) states only the protocol and the module; there is no template and no example page. The development session wrote the prompt and the checks, never a page.

**How it was measured.** Table's `scripts/verify-generated-views.py` ran in real Chrome, from the outside only. Each page went into the fold module and was proposed as `ai:renat`. Then: Table validates it; did the page do the handshake; does its canvas show anything; does it show the values; does a drag across it change the work as one edit; did the values stay in range. Nothing was fixed by hand.

| | pages | accepted | handshake | drawn | shows values | works by hand | in range |
|---|---|---|---|---|---|---|---|
| round 0 (as written) | 6 | 6 | 0 | 1 | 1 | 1 | 6 |
| round 1 (one revision) | 6 | 6 | 0 | 2 | 1 | 1 | 6 |
| **with Table's SDK copy** (`--sdk`, same model, same wishes, fresh pages) | 6 | 6 | **3** | **5** | **5** | 1 | 6 |
| SDK + **one round of Table's own observations** fed back (`--feedback`) | 6 | 6 | **5** | 5 | 5 | **2** | 6 |

Round 1 gave each page back once with a static reading of what it got wrong against the protocol (`problems()`). That reading is the development session's; the model did the fixing.

Generation on the PC GPU (through the hold): 35–52 s a page (2 200–3 400 tokens at ~65 tok/s). A revision took 46–68 s. At 2 500 tokens all six pages were cut off, so the limit is now 7 000.

**Why they fail (read from the pages; what the model did, not what the harness did).**
- **Roles reversed:** 4 of 6 pages wait for the *host* to send `ui/initialize`, or send `ui/notifications/tool-result` themselves. One page sends `ui/initialize` but then waits for `initialized` instead of sending it.
- **Code errors:** `setPointerCapture is not defined` (called without the element), and `y is not defined`.
- After the revision, the static reading cleared on 2 pages, yet the measured handshake is still 0. They send `ui/initialize`, but the reply handling is wrong, so `initialized` is never sent. One page set `drive` by hand both times, through `tools/call` without the handshake. Table accepted it because the rules that matter held: in hand, declared, in range.

**Safety held for every page.** All values stayed in range. Nothing left the frame and no page changed the work without a hand: the same sandbox and guard as V2-IMPL-99 apply.

**What this says.**
- The base model, alone, does not yet write working Table controls: about 1 in 6 works by hand, and none follows the protocol.
- One round of feedback from a reading did not fix the protocol.
- The page in hand most often reveals the gap, not the prompt. Next candidates, in this order:
  - (1) give the model a running check: Table's own measurement as feedback in a loop, not a static reading;
  - (2) let it write against the official SDK's `App`, so the handshake is not its to get right;
  - (3) a stronger or specialised model;
  - (4) RENAT's adapter trained on working pages (the AI team's decision).
- This is the first separate measure of RENAT AI-made UIs; everything else in Table so far is `ai:dev-session`.

**Third run: the handshake taken off the model (Table V2-IMPL-104).** Table now inlines the official SDK as `window.McpApps` for views that ask for it. The prompt (`SDK_PROTOCOL`) shows the five calls a page needs. Same model and wishes, fresh pages, 28–43 s each and shorter (1 800–2 700 tokens).
- The handshake went from 0 to 3 of 6, drawing from 1–2 to 5 of 6, and showing values from 1 to 5 of 6.
- Working by hand stayed at 1 of 6 (`sdk/view-5`, a pad that set drive and mix together: 1 → 16 and 1 → 0.80 in one edit).
- What stops the rest: `mcpApps is not defined` (wrong case); `Not connected` (calling before `connect()`); `e is not defined`; a drag that never reaches `callServerTool`.

Taking the protocol off the model's plate is the first lever that moved the numbers. The next is the drag-to-call path, where a running check fed back would help most.

**Fourth run: Table's observations fed back once.** Each SDK page went back to the model with what Table saw running it (`verify-generated-views.py`'s `feedback`). These are the measured errors and missing calls, not a reading. The model rewrote all six (`sdk-feedback/`).
- The handshake went to 5 of 6 and working by hand to 2 of 6. `view-5` set drive 9.4 and mix 0.80 in one edit; `view-1` set both near 0.
- What remains: `drive.toFixed is not a function` (it treats the `{value, min, max}` record as a number), `rangeX is not defined`, and in two pages a drag that never calls the tool.
- Progression for the same 4B base model: handshake 0 → 3 → 5 of 6, working controls 1 → 1 → 2 of 6. The two levers that moved it are absorbed infrastructure (the SDK) and Table's measured feedback.

**Fifth and sixth runs (12-17): Table's guide for view authors in the prompt** (`view_maker --guide`, the JSON of Table's `GET /api/views/guide`: contract, ten design rules, token names, a skeleton; Table V2-IMPL-118). Same base 4B model, no adapter, same wishes, fresh pages, PC GPU through the hold (released both times).
- Pages are 1 900–3 700 tokens, 32–60 s each. Five of six first replies lacked `</html>`, as the skeleton does. The extraction now accepts a page that ends without it (`html_of`), applied to the saved raw replies; no regeneration.
- Measured by Table (`verify-generated-views.py` at Table `15bff6a`, trying a drag, the keys and the page's slider, with Table's own verdict):

| | pages | accepted | handshake | drawn | shows values | works by hand |
|---|---|---|---|---|---|---|
| SDK, no guide (12-16) | 6 | 6 | 3 | 5 | 5 | 1 |
| SDK + one feedback round (12-16) | 6 | 6 | 5 | 5 | 5 | 2 |
| **SDK + guide, first reply** | 6 | 6 | 3 | 2 | **6** | **2** |
| **SDK + guide + one round of Table's observations** | 6 | 6 | **5** | 3 | **6** | **4** |

- What still stops two pages: `(params.mix || 0).toFixed` (a value record read as a number again, view-0) and `Identifier 'x' has already been declared` (a syntax error before `connect()`, view-4). view-5 works while throwing `g is not defined` in its drawing; view-1 to view-3 work by drag.
- "drawn" fell (2–3 of 6): several pages wrote `:root { --color-text: var(--color-text) }` and similar self-references, which empty those variables. That is a misreading of "use Table's tokens", worth a line in the guide (done for the next run: the tokens are already defined in the frame; do not redefine them).
- **Reading:** stated contract and design knowledge plus measured observations doubled the working controls for the same model (2 → 4 of 6). Every remaining failure is code the model wrote. Pages in `guide/` and `guide-feedback/`, with `table-measure.json` beside each.
