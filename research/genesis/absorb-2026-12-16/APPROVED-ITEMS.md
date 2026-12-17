# Items approved 2026-12-16 13:02 KST: version, source, licence, scope, hash

Nothing beyond these four items was downloaded or installed.

## 1. Kymatio (JTFS), sandbox only
- PyPI `kymatio==0.3.0` was tried first (wheel sha256 `e517113bc98a52795144eb80549f0686ee8a57dbbd9839b935f10dbceba0ec6b`).
  It has **no JTFS**, and `kymatio.numpy` fails to import with current scipy (`sph_harm` was removed).
- Replaced by a source install of GitHub `kymatio/kymatio` main, commit `50d7461db6111eb4b20d32e670a5556d4da6134f`
  (2026-06-09), BSD-3-Clause, `pip install --no-deps .`. Dependencies were already present; nothing else was installed.
  `TimeFrequencyScatteringNumPy` works.
- Cost: on CPU, 4.4 s for a 2 s clip at 16 kHz with the light configuration in `scripts/syn/jtfs_eval.py`. That is too slow
  to use inside search, so it serves as an independent final check only.
- Alternatives found, not installed: WaveSpin (OverLordGoldDragon, `dafx2022-jtfs` branch) and jtfs-gpu (cyrusvahidi).
  The Kymatio torch backend on the PC GPU would be the first path to try if JTFS is ever needed inside a loop.

## 2. `scripts/pc/text_embed.py`, PC runner
- Runs locally with the existing Gemma-4 snapshot `MODEL:gemma4-hf`, revision `4ecc2ba63bcac23ba4a767fc87025b1450f84c9c`.
  It downloads nothing.
- Added to `$AllowedPyScripts` in the PC `runner.ps1` with the approval comment. Backup: `jobs-held/runner.ps1.bak-20261216b`.
- Input `var/emb/phrases.json` holds 87 phrases from the EMB fixtures. Output is a float16 npz.
- Status: the job is queued as `7-0002`, but **not run**. The runner is down; see F-043.

## 3. Audiobox Aesthetics (Meta, CC-BY-4.0), independent evaluation only
- Code is vendored in `third_party/audiobox_aesthetics` (12-12 commit 444a2af).
- Checkpoint: the existing copy from 12-12 (`D:\renat-models\aes\checkpoint.pt`, 415,520,834 bytes) was reused.
  No new download was made.
- Sandbox copy sha256: `a4931a7a01c3e6733352e9d85371835f03bf9135f8b31e1583c23538811d4a32`. It came from the runner fetch
  under the allowlisted prefix `https://huggingface.co/facebook/audiobox-aesthetics/`.
- Use: an observation channel only. It is never an objective or a reward. A1 (12-12) found that it hears defects but
  rates a boring control highest.

## 4. Korean streaming Zipformer int8 ONNX, not downloaded yet
- The user directive says not to build a separate ASR, and to compare against Table's sherpa-onnx and SenseVoice. That
  Table implementation is not in any pushed Table branch or PR head as of 13:30. The download waits until it is located,
  so that only the model Table actually needs comes down.

## 5. Approval 12-16 15:41: Zipformer 174M (comparison only) and the Zeroth-Korean test split. Rights re-checked against official sources
**Model weights vs training data, kept apart:**
- **Weights:** `kangkyu/icefall-asr-ko-streaming-zipformer-174m`. Repo licence tag `apache-2.0`; the README says Apache 2.0
  applies to code and released weights (`epoch-99.pt` and the ONNX files).
  - Required credit: the BibTeX citation, or "Model: icefall-asr-ko-streaming-zipformer-174m / Source:
    https://huggingface.co/kangkyu/icefall-asr-ko-streaming-zipformer-174m". icefall, k2 and the three AI-Hub datasets
    are listed as built-on works.
- **Training data:** only AI-Hub. KsponSpeech (dataSetSn 123, 964 h), free-conversation adult speech (109) and meeting
  speech (132), about 6,500 h in total.
  - AI-Hub FAQ: models trained on AI-Hub data are 2차 저작물 (derivative works) and may be used commercially, sold or
    distributed.
  - Obligations: credit the dataset name and aihub.or.kr; never redistribute the raw data.
  - Safe-zone (안심존) datasets need a separate application, review and approval. None of the three datasets is
    marked as safe-zone in the model card; this has not yet been checked on each dataset page.
  - Not covered by the FAQ: overseas use. The model README itself says terms differ by dataset and usage context,
    including overseas use.
- **Decision:**
  - Comparison and evaluation on the PC: allowed by the approval.
  - Product integration into Table, and any transfer or distillation of the weights: **on hold**, until the three
    dataset pages (109, 123, 132) are checked for dataset-specific terms and overseas use. The FAQ alone does not settle
    those.
- **Download scope:** only the chunk-32 int8 streaming set: encoder (156,838,446 B, sha256 `d07cbf51…`), decoder
  (`f5dfa6c8…`), joiner (`64efd9ae…`), plus `tokens.txt` and `SHA256SUMS`.
  - Not downloaded: `epoch-99.pt` (623 MB) and the chunk-16/64 encoders.
  - The sha256 pins come from the Hub tree listing; the runner checks each file and records its hash.

**Zeroth-Korean (OpenSLR SLR40):**
- Licence: CC BY 4.0. Credit: the Zeroth Project (Lucas Jo, Atlas Guide; Wonkyum Lee, Gridspace).
- The official distribution is one `zeroth_korean.tar.gz` of about 10 GB (train 51.6 h, test 1.2 h with 457 utterances
  from 10 speakers).
- To download only the test data, the test split is taken from the Hub mirror `kresnik/zeroth_korean`:
  `data/test-00000-of-00001.parquet`, 59,847,930 B, sha256 `2f6382b9…`, 457 rows. CC BY 4.0 permits redistribution
  with attribution.
- After download, the row count and speaker count are checked against OpenSLR's 457 utterances and 10 speakers before
  use. If they do not match, the mirror is not used.
- **Use:** evaluation only. Never training.
- **Dataset page 123 (KsponSpeech, "한국어 음성", released 2019-05-15), checked:**
  - not marked as safe-zone;
  - "내국인만 데이터 신청이 가능" (only Korean nationals may apply for the data), and download needs approval;
  - no statement on commercial or overseas use on the page itself; it links to the general terms of use;
  - no attribution text beyond the KsponSpeech reference paper.
- The nationals-only rule governs access to the raw data; whether it reaches overseas use of derivative models is not
  stated. Integration stays on hold. Pages 109 and 132 are still to be checked.
- **Downloaded 12-16 15:54–15:55** (runner jobs 7-0010 to 7-0015, sha256 checked by the runner):
  - encoder chunk-32 int8: 156,838,446 B, `d07cbf51…`
  - decoder: 1,544,210 B, `f5dfa6c8…`
  - joiner: 1,270,777 B, `64efd9ae…`
  - tokens.txt: 20,844 B, `435dfb9e…`, which matches the repo's own SHA256SUMS
  - SHA256SUMS: `1892e8a5…`
  - Zeroth test parquet: 59,847,930 B, `2f6382b9…`
  - Location: `D:\renat-models\asr-zipformer-ko-174m\`, `D:\renat-models\eval-zeroth-korean\`
- **Blocked before the comparison can run:**
  - Reading the parquet needs pyarrow. Its install in the sandbox was refused by the auto-mode classifier, and the PC
    venv does not have it.
  - Running both models needs the sherpa-onnx runtime (the Python wheel, or Table's WASM builds) and SenseVoice Small
    int8 model files outside a WASM bundle.
  - These are installs and downloads that need the user's approval.
  - The 457-utterance and 10-speaker check of the mirror is pending for the same reason.

## 6. Approval 12-16 18:25: sherpa-onnx, SenseVoice Small int8 and pyarrow, in an isolated evaluation environment
- **Where:** a new `tools\eval-venv` on the PC, created by a new runner job type `eval_env` from the fixed
  `scripts/pc/requirements-eval.txt`.
  - `train-venv` is untouched.
  - `asr_eval.py` is allowlisted to run **only** in the eval venv.
  - Size: 211.8 MB.
  - Nothing was installed in the sandbox: the earlier sandbox pip attempt was refused by the auto-mode classifier,
    and it was not retried there.
- **Installed (all wheels from files.pythonhosted.org, i.e. PyPI; `pip --report` kept in `emb-2026-12-16/asr/eval-env-pip-report.json`):**

| Package | Version | Licence | Wheel sha256 (prefix) | Why |
|---|---|---|---|---|
| sherpa_onnx | 2.0.4 (= Table's WASM runtime version) | Apache-2.0 | ede4c032… | ASR runtime |
| sherpa-onnx-core | 2.0.4 | Apache-2.0 | c4ae7a06… | its native libraries |
| pyarrow | 26.0.1 | Apache-2.0 | 9379f0d1… | read the Zeroth parquet |
| soundfile | 0.14.0 | BSD-3-Clause | 299491d3… | decode audio |
| numpy | 2.5.5 | BSD-3-Clause and others | 919eb420… | |
| cffi | 2.1.1 | MIT-0 | f53e442b… | soundfile dependency |
| pycparser | 3.12 | BSD-3-Clause | a076f3f4… | cffi dependency |
| typing_extensions | 4.16.0 | PSF-2.0 | 481caa48… | soundfile dependency |

- **SenseVoice Small int8 is the identical model Table runs, not a second download of a possibly different version:**
  - Fetched Table's own pinned archive `sherpa-onnx-wasm-2.0.4-vad-asr-sense-voice-int8-silero-vad.tar.bz2` from the
    k2-fsa GitHub v2.0.4 release (166,545,914 B, sha256 `83972855…37b`, which matches Table's `fetch-voice.ts` pin).
  - Unpacked from its Emscripten .data by the loader's file table:
    - `sense-voice.onnx`: 239,233,841 B, `c71f0ce0…`
    - `silero_vad.onnx`: 643,854 B, `9e2449e1…`
    - `tokens.txt`: 315,894 B, `f449eb28…`
  - Licences per Table's VOICE.md: FunASR model licence (use, modification and commercial use with attribution);
    Silero VAD MIT; runtime Apache-2.0.
- **Zipformer 174M:** comparison only, as instructed. No integration and no weight transfer until the AI-Hub data
  rights are settled.

## 7. ACE-Step 1.5 2B Turbo: approved 12-16 22:02 KST for download and isolated, offline local evaluation only
- **Approval scope:** local evaluation. Absorbing, distilling or retraining on its weights is decided separately,
  after rights and feasibility are confirmed.
- **Official sources (pinned):**
  - **Weights:** HF `ACE-Step/Ace-Step1.5`, revision `19671f406d603126926c1b7e2adc169acbcade22` (lastModified
    2026-02-03).
  - **Code:** GitHub `ACE-Step/ACE-Step-1.5`, commit `ca1e85fe9430179831e6bc6be790c332190a3866` (2026-08-29).
- **Files fetched** (LM 1.7B **not** fetched; the README recommends DiT-only for GPUs with ≤ 6 GB):

  | file | bytes | sha256 (HF LFS oid) |
  |---|---|---|
  | `acestep-v15-turbo/model.safetensors` (2B DiT) | 4,787,825,604 | `3f6e0797…422d7` |
  | `vae/diffusion_pytorch_model.safetensors` | 337,431,388 | `da17edb6…9a99b0` |
  | `Qwen3-Embedding-0.6B/model.safetensors` (text encoder) | 1,191,586,416 | `0437e45c…e23fd` |
  | `Qwen3-Embedding-0.6B/tokenizer.json` | 11,423,705 | `def76fb0…b4b50a` |
  | `acestep-v15-turbo/silence_latent.pt` | 3,841,215 | `a778e9dd…6358b` |

  - Configs, tokenizer text files and the two model `.py` files: hashes are recorded after download.
  - About 6.3 GB of weights in total.
- **Licence:** MIT (code and model card).
  - The weights pull in Qwen3-Embedding-0.6B (Apache-2.0 upstream). Its exact licence file is still to be checked.
- **Training data, as the model card states it:** a "legally compliant dataset" of professionally licensed tracks,
  public-domain and royalty-free music, and synthetic MIDI-to-audio. No amounts or sources are listed, so
  **provenance is unverifiable from the card.**
- **Output rights:** the model card says generated music may be used commercially. The GitHub disclaimer warns of
  possible copyright infringement through stylistic similarity and asks users to check originality and disclose AI
  involvement.
- **Distillation and retraining rights:** MIT allows use, modification and derivatives. Neither the model card nor the
  README addresses distillation. The data-provenance uncertainty above is the open risk for absorbing its knowledge.
  **Not decided; evaluation only.**
- **Environment:**
  - a separate `tools\ace-venv` (its own torch cu128 wheel), built only from `scripts/pc/requirements-ace.txt`, which
    is written after reading the pinned code's dependencies;
  - `train-venv` and `eval-venv` untouched;
  - runs offline (HF/Transformers offline variables), only `scripts/pc/ace_eval.py`, only in that venv.
- **Runner:**
  - allowlist: exact-revision prefixes;
  - backup: `jobs-held/runner.ps1.bak-20261216f`;
  - parse check: 0 errors;
  - jobs 8-0019 to 8-0038.
- **Downloaded 23:00–23:12; every LFS file matched its pinned sha256.** Weights total 6,332,108,328 bytes (DiT 4,787,825,604 + VAE 337,431,388 + Qwen3-Embedding 1,191,586,416 + tokenizer 11,423,705 + silence latent 3,841,215 + small files). Recorded
  hashes:
  - code zip `108e45dffc7eb62af98d781c4159aa63a2b7a241186734e3e065279da7fc198d` (9,148,700 B); licence file: MIT,
    "Copyright (c) 2026 ACEStep";
  - `config.json` = `acestep-v15-turbo/config.json` `74745ff7…d400a`;
  - `configuration_acestep_v15.py` `b89870c5…96dc5`;
  - `modeling_acestep_v15_turbo.py` `c1ab0dd5…82444`;
  - `vae/config.json` `14e01990…0ccd2`;
  - Qwen3-Embedding files: config `bb23c160…59420`, vocab `ca10d7e9…10910`, merges `8831e4f1…904d5`,
    tokenizer_config `443bfa62…7fa0`, special_tokens_map `76862e76…a1ecd`, added_tokens `c0284b58…3c680`,
    chat_template `87a2728c…396b5`;
  - README `69d69b89…451a0`.
- **Disk:** D: had 88.3 GB free after the code download. The eval venv is being built by job 8-0039 (size to be
  recorded).
- **The two model `.py` files** are executed by the evaluation (`trust_remote_code`-style). They were read from the
  pinned revision. Code review notes go in `research/genesis/emb-2026-12-16/ace/REVIEW.md` before the result is used.
- **ace-venv built** (job 8-0039, 23:12–23:20, exit 0): **6,330 MB** at `tools\ace-venv`, 69 packages.
  - Includes torch 2.7.1+cu128, transformers 4.57.6 and torchao 0.16.0, from download.pytorch.org and PyPI.
  - Every package's version, source host and sha256 is in
    `research/genesis/emb-2026-12-16/ace/ace-venv-lock.txt`, and the freeze is in `ace-venv-freeze.json`.
  - `train-venv` and `eval-venv` were not touched.

## 8. Demucs + Basic Pitch: approved 12-17 07:16 KST for official code and weights, an isolated environment, and offline local evaluation
- **Approval scope:** product integration, distillation and retraining are decided separately.
- **Demucs**
  - **Code:** the maintained fork `adefossez/demucs` (MIT; v4.1.0, which moved weights to Hugging Face). The author
    left Meta for Kyutai.
  - **Weights:** HF `adefossez/HTDemucs`, revision `cbc8a9b1a87023b7fd74e7b3412e6321c0eab003`.
    - `955717e8.safetensors` 84,025,440 B, LFS sha256 `d9fa1413…576dd`;
    - plus `955717e8.json`, `htdemucs.yaml` and `README.md` (their hashes are recorded at download).
  - **Weights rights: unclear, so evaluation only.**
    - The Demucs README states that the weights' licence "is not clear". MusDB contains research-only data, and the
      6-source model was trained on Meta-internal data, likely CC-NC-BY.
    - The HF card carries no licence field. Third-party re-packagings disagree (MIT vs CC BY-NC 4.0), and an HF
      discussion questions an `mit` tag.
    - Treated as **non-commercial research weights**: local evaluation only, never shipped, never distilled without a
      separate decision.
  - **Training data:** MUSDB18-HQ plus 800 extra songs (htdemucs). Stems produced from ACE outputs are evaluation
    artefacts.
- **Basic Pitch**
  - **Code:** `spotify/basic-pitch` (Apache-2.0). The README also mentions "the GPL License" without explaining it;
    recorded as an open question.
  - **Weights:** shipped inside the package (TF, ONNX, TFLite, CoreML); the ONNX backend is the Windows default.
    Weights licence not stated separately.
  - **Training data:** not stated in the README (the ICASSP 2022 paper, to be checked).
  - The README lists Python 3.7–3.11; the PC has 3.12. Installation is attempted and the result recorded.
- **Environment:** a separate `tools\rev-venv` (its own torch cu128), built from `scripts/pc/requirements-rev.txt`.
  - train, eval and ace venvs are untouched.
  - `scripts/pc/rev_eval.py` runs only there, offline (downloads disabled by environment and code; Demucs loads from a
    local folder).
- **Runner:**
  - backup `jobs-held/runner.ps1.bak-20261217a`;
  - parse check 0 errors;
  - jobs 9-0001 to 9-0007 (self-update, venv, 4 fetches, probe).
- **Rights of results:** stems and MIDI derived from ACE outputs inherit ACE's terms plus the separator's research-only
  status. Evaluation and analysis only.

### §8 addendum (12-17 07:35): fetched file hashes (sha256, D:\renat-models\demucs-4.1\htdemucs)
- 955717e8.safetensors d9fa14133cfcc034a6758923bb3a8ca9f8dfd0b582134643bbf83f72c17576dd
- 955717e8.json 12540373de858920b60002ebfbe17738860dbf2e89df625dc3b7875af2d28491
- htdemucs.yaml 239c445d0b14454d541ad8bd9bb271c9e536d267e8a4625208744cbb2e7bb66c
- README.md b34c13f1b6c3473bf44978f70b5c62666ee309514d6d50b34cf44827f9a38104
- Basic Pitch weights: bundled in the PyPI wheel basic-pitch==0.4.0 (Apache-2.0), ONNX `nmp.onnx` used; no separate fetch.
- Generated stems and transcriptions of ACE pieces stay local (D:\renat-models\demucs-4.1\out-ace and the sandbox); not committed.

## §9 allin1 (All-In-One music structure analyzer), approved 12-17 08:12 KST: download, isolated environment, local offline evaluation
- **Rights:**
  - **Code:** github.com/mir-aidj/all-in-one, MIT, pinned commit 18e78903c0365147a2c5d4e5e57ebf88cb7d800e (package
    version 1.1.0). It was cloned for review into the sandbox only and is not vendored into the repo.
  - **Weights:** HF taejunkim/allinone, MIT, revision 379e5fd010b3fdd0ee8381ff8cbcfa51d70b5c19. Only the 8
    harmonix-fold* files were fetched (1,400,571 B each), each sha256-verified by the runner (jobs 9-0016–9-0023)
    and again at load time:
    - fold0 0db596df…, fold1 607b4864…, fold2 67c28ec7…, fold3 446d0567…
    - fold4 96327222…, fold5 c87f162a…, fold6 13e7e639…, fold7 b888b7fb…
    - full hashes are in scripts/a1/run_a1.py.
  - **Pickle safety:** the checkpoints hold only OrderedDict, FloatStorage and _rebuild_tensor_v2 (checked with
    pickletools). They load with torch.load(weights_only=True).
  - **Training data:** the Harmonix Set annotations (public). The audio is commercial pop and is not distributed
    with the model. RENAT never trains on allin1 outputs here; evaluation only.
  - **Outputs:** analyses of RENAT's own audio and the locally generated ACE pieces. They stay local or in
    research JSON (beats, sections), with no third-party audio.
- **Isolated environment:**
  - The sandbox venv `/home/claude/venv-a1` sees system torch through a .pth file; the existing training envs are
    unchanged.
  - Added packages: madmom (built from git main @ 27f032e8, BSD code; no madmom NN model files are loaded on this
    path, only spectrogram and DBN decoding), omegaconf 2.3.0, hydra-core 1.3.2, scipy 1.18.1, allin1 (--no-deps).
  - Freeze: rev-2026-12-17/a1-venv-freeze.txt.
- **NATTEN:**
  - No wheel is available, so RENAT's own pure-PyTorch implementation stands in (scripts/a1/natten). It passed
    brute-force checks (2283 window cases plus 1-D and 2-D tensor equivalence) and the end-to-end beat/BPM check
    (REV-3 part 3).
  - demucs.separate is stubbed. allin1 receives the htdemucs stems already produced under §8, the same model allin1
    itself uses.
- **Runner:** allowlist line added for the pinned HF revision prefix only.
- **Not approved:** product integration and distillation stay separate.

## §10 Anticipatory Music Transformer + PDMX, approved 12-17 08:45 KST
**AMT**
- **Weights:** HF stanford-crfm/music-medium-800k, apache-2.0, revision 93b6eb7e09bad33be6cb2ebd50ce5279cbfde7f6.
  - pytorch_model.bin is 1,438,866,529 B, sha256 7af65dbabb2f6b7df9df03c2ea5b1909b74043591ba578fb663d80fcf82241ad,
    verified by the runner (job 9-0027). config.json and README.md were also fetched.
  - The pickle holds only tensors (weights_only=True load).
- **Code:** github.com/jthickstun/anticipation @ af37397922665a0fb8d474d7988b0f3755a38d45, Apache-2.0. The codeload
  zip is used in place (zipimport); nothing is installed.
- **Training data of AMT:** Lakh MIDI (CC-BY 4.0, known to contain copyrighted works). AMT outputs are therefore used
  for evaluation only. They are not training data for RENAT; distillation stays a separate decision.
- **Environment:** a separate PC venv `tools\amt-venv` (job 9-0034): torch 2.7.1+cu128, transformers 4.46.3,
  safetensors, mido 1.3.3, numpy<2.3, tqdm. The runner enforces that amt_eval.py runs only in it. Other venvs are
  unchanged.
- **Loading findings, recorded:**
  1. With transformers 4.46 the default SDPA attention ignores `scale_attn_by_inverse_layer_idx` (true in the
     config). NLL on PDMX test MIDI was 5–11 nats/token with SDPA and 0.35–1.55 with `attn_implementation="eager"`.
  2. fp16 is not used on Turing (fp32).
  3. `token_out_embeddings` is None in the checkpoint, so the tied head is correct.

**PDMX (Zenodo record 15571083, v9)**
- **Rights:** the package is CC BY 4.0; the scores are public domain or CC-0 per MuseScore metadata. Only rows with
  `license_conflict == False` are used.
- **Files fetched** (MD5 matched against Zenodo):
  - PDMX.csv: md5 30392ccf…, sha256 fc2187e7e09185f4b28be57b6478a96a1243a037f8fd13624f17de2d8bfd44bd
  - mid.tar.gz: md5 d920a21b…, sha256 e444f9b466f02c9a054d31478c9886847f39c575a65ec45a0aaa1a5ee088c1d1
  - subset_paths.tar.gz: md5 092eee41…, sha256 17529103f66af71bd313369029c0901a143049bf6fcaecdfd11f5ca588df4377
- **Not fetched:** pdf (9.6 GB), mxl, data.
- **Use:** training RENAT's own arrangement network (ARR-1/2). Attribution: Long, Novack, Berg-Kirkpatrick, McAuley,
  "PDMX", ICASSP 2025. The data stays local (PC D:\renat-models\pdmx, sandbox /home/claude/data); none of it is
  committed to the repo.
