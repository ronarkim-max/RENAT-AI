# Proposal to Table (E0/E1): the minimal input-event shape the AI resolver needs (12-16)
This is not a new system. It is the minimum fields the AI side needs on Table's existing clock / take / events, so the EMB-A2 resolver (`scripts/embodied/coref.py`, ~2 ms per decision on CPU) can run on recorded and live input. Table owns the schema; please adjust names to the existing contract.

```
{ "t": 12.437,                 // seconds on the work clock (the same clock as audio/frames); monotonic
  "src": "mic|asr|hand.left|hand.right|mouse|pen|gaze|midi|...",
  "frame": "screen|canvas|world|device",   // the coordinate frame; device units are never claimed as world units
  "kind": "word|partial_word|point|pinch|grab|release|stroke|select",
  "value": {...},              // word: {"text","final"}; point: {"x","y"} (or a ray); pinch: {"span","ratio"}
  "conf": 0.0-1.0,             // tracker/ASR confidence; a lost hand is conf 0 or absent, never a stale position
  "target": {"node": "v1src", "rev": 41} | null,   // when the UI already knows what is under the cursor
  "rev": 41 }                  // the graph revision the input was made against (stale results must not overwrite newer edits)
```

- **Resolver output:** `{target, attr, dir, mag, conf, evidence}`. It is applied only as a **reversible preview** (Table preview/commit). Commit happens on an explicit or confirmed intent; below a confidence threshold the user is shown candidates.
- **Fast path:** pointer and pinch are deterministic and continuous (≥ 30 Hz) and never wait for the resolver. The resolver runs on word or pinch events (micro-turns) only.
- **Needed from Table E1:** a replay fixture of real recorded input in this shape (webcam hand landmarks + ASR words + the work), so the same resolver is measured on real input.
