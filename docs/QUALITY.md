# Flint extension quality report

Scope: what is validated, with what evidence, and what remains open. Failed or
inconclusive checks stay visible until they pass.

## Environment

- GPU: AMD Strix Halo (gfx1151), ROCm 7.2.1
- Gufo (0.5.0 release validation): v0.36.0 `4a7d8c6`, extension API **0.3.42**
  (series 0.3) — the same host tree as 0.4.0. Earlier sections below were measured
  on the 0.3.x line as noted (v0.31.0/0.32.0 for 0.2-series gates, 0.35.0 for the
  0.4.0 PR reviews).
- Build: `gpu-test` preset (`RelWithDebInfo`, HIP on, tests on), option-aligned
  per-tier flags matching the reference fork's builds (fast-math on the vendored
  GEMM/mmq/w8a8 tiers; Flint's own kernels stay `-O3`)
- Extension revision: `0.5.0` at `dcccec1bec9941973c6e6e0e66273b8db1953c89` (tag
  `v0.5.0`); the release battery ran on the identical tree at `58bc87c`. The
  0.2.0/0.3.0 sections predate it (revision `efacf0e`, provenance `6dc4ce0`),
  and the 0.4.0 section was measured at `cf9f7aa`.
- Oracle for all parity gates: pinned `llama.cpp` b11804 ROCm build, CPU mode,
  `flint-UD-Q4_K_XL.gguf`, fixed seed — the baseline does not drift the way a
  rebuilt reference binary would

## Passing checks

| Check | What it covers | Evidence |
| --- | --- | --- |
| `flint.config` | Architecture config parsing from GGUF metadata (in-memory containers) | `tests/config_test.cpp` |
| `flint.probe` | Artifact probe: `general.architecture == "flint"` detection, negative cases | `tests/probe_test.cpp` |
| `flint.ops` | Vendored HIP operators vs host reference: `RmsNormRows` (grouped), `SiluScale` | `tests/ops_test.cpp`, gfx1151 device |
| Registration | `gufo diagnose --section extensions` lists `flint` with provider available; in-tree models coexist in the same binary | re-verified 2026-11-07 on the option-aligned build |
| Link isolation | No symbol collisions with in-tree `qwen38_flash_next`, `gufo_qwen_text`, `gufo_core` (namespaces moved under `gufo::vendor::*`) | link of `gufo` with all extensions included |
| G5 (distribution) | T1.0 p0.95 k20 word distribution vs the pinned llama.cpp oracle, 200 rows/arm on the option-aligned binary: same support, same ordering, TV=0.0300 (<= 0.25), no missing rows | `evidence/g5-verdict-fresh.log`, 2026-11-07 |
| G8 (concurrency determinism) | Identical greedy output across 1..8 concurrent sessions (1508-char stream, 1 distinct) | re-run 2026-11-07 on the option-aligned binary: `evidence/g8-final-fresh.log` |
| GX (greedy determinism) | Two independent greedy captures bit-identical per binary — the extension and the reference fork each self-check PASS on all five prompts (no run-to-run drift) | `evidence/gx-self-final.log` (2026-11-07); cross-binary record in `evidence/gx-determinism-and-parity.log` |
| Build reproducibility | The option-aligned binary reproduces the pre-reboot gate run bit-for-bit: every G4 delta matches the 2026-11-06 run to 4 decimals against the independently re-recorded oracle baseline | `evidence/fresh-run-digests.sha256`, `evidence/g4-ours-vs-oracle-fresh.log` |
| Nix flake | `nix flake check` passes; the flake pins Gufo `6cc8a42` and builds+registers the extension (provider available on gfx1151) | 2026-11-07; runtime closure: 178 store paths, MIT top-level license, ROCm 10.1 stack dominates |
| Component-cache reuse | Warm-path output byte-identical to cold path for the same prompt ("What is 2+2?" -> `4`); serve logs show `reuse=ram`, `cached_tokens=1208`, `prefill_tokens=0` at ~2.8x lower latency | captured 2026-11-05 (transient script lost in the Nov 7 reboot; re-queued for `evidence/`) |
| Reasoning split | Flint's XML framing (`<think`/`</think`, the literals its chat template uses) is registered as both `ReasoningBudgetTags` and `ReasoningDelimiters`. The host splits the block: `reasoning_content` holds the thought, `content` the answer, and `reasoning_tokens` counts the block (7/61 tokens across probes) | captured 2026-11-05 (transient script lost in the Nov 7 reboot; re-queued for `evidence/`) |
| Reasoning budget | `reasoning_budget_tokens=16` forces the close at 16 reasoning tokens then emits the answer; requires `TokenizeControl` to resolve the special-token pair, so it is overridden with `parse_special_tokens` | captured 2026-11-05 (transient script lost in the Nov 7 reboot; re-queued for `evidence/`) |
| Depth curve (full) | Serial cold-prefill over HTTP at 131072 ctx, six depths x 3 runs: 8183 tok -> prefill 488.5 t/s, decode 64.2 t/s; 32748 tok -> 1137.3 t/s, 51.1 t/s; 65265 tok -> 1133.0 t/s, 40.2 t/s; 130808 tok -> 1035.8 t/s, 27.59 t/s (sd 0.24). Shallow depths are TTFT-dominated by the monolithic snapshot copy (see gate notes) | `evidence/depth-q4-summary.json`, `evidence/depth-q4-deep-summary.json`, raw rows in `evidence/depth-q4*.jsonl` |
| API boundary | Series-0.2 component-cache-only continuation; every include lands on the audited `gufo/ext/SURFACE` (the only exception, `gufo/ext/generated/flint_constants.hpp`, is host-generated from `extension.json`); no private `gufo/` includes | `grep` over the tree vs `include/gufo/ext/SURFACE` |
| Sampling defaults | One function sets both `TextRunnerDescriptor::sampling_defaults` and `TextProvider::sampling_defaults` (temp 0.6, top_p 0.95, top_k 20) | `runner.cpp` `FlintSamplingDefaults`, `provider.cpp` registration |

## Gate notes

### G4 (near-tie logit parity vs the oracle), 2026-11-07

Baseline: fresh oracle capture (pinned llama.cpp b11804, CPU, greedy + top-20
logprobs per token, 8 prompt classes at 512-token depth). Two serve arms were
scored against it with the harness's rank+delta verifier.

**Extension (option-aligned binary): 6 of 8 rows pass.** Every verified fork is
a rank-#2 near-tie, deltas 0.0169–0.2075. Two rows fail:

- `ascii` — rank #2, delta 0.5947, just over the harness's 0.5 envelope. The
  envelope was calibrated on the UD-Q6_K_XL stack; the harness itself documents
  that coarser artifacts need a wider bound. On Q4 the oracle's top-2 at that
  position is a genuine near-tie ("Maybe initials" vs "Maybe first letters").
  Resolved by the Q4 envelope calibration below: under the calibrated bound
  this row passes (7/8).
- `whitespace` — the oracle's own token stream for this row fails the
  harness's rebuild check (`full.strip() != recorded full`), so the fork point
  cannot be verified. Oracle-side harness limitation, not a serve-side defect.

**Envelope calibration (Q4).** The 0.5 delta / rank-3 envelope in the gate
harness was calibrated on the UD-Q6_K_XL stack. To decide the correct Q4
envelope we measured the pinned oracle's *own* prefill-vs-decode
disagreement: 397 near-tie positions re-scored through the batched-prefill
path and compared against the decode capture (pipeline validated — the
position-0 top-1 reproduces the capture on all 8 rows; 3339/3342 capture
positions align). Results:

- the oracle flips its own top-1 on **15.9%** of near-tie positions
  (63/397); every flip sits at a decode top1-top2 gap < 0.478 — none are
  structural disagreements;
- self-flip deltas: 89% within 0.5, tail to **1.335** (P95 0.709);
- the oracle's own pick fell as far as **rank 4** (once).

So the committed envelope (0.5 / rank 3) is *stricter than the oracle is
consistent with itself* on Q4. Proposed Q4 envelope: **delta <= 0.8 (P97 of
self-flips), rank <= 4** (covers the full observed rank range). Applied via
the harness overrides (`g4-compare --max-delta 0.8 --max-rank 4`):

- extension: **7/8** — `ascii` (rank 2, delta 0.5947) passes; only the
  oracle-side `whitespace` unverifiable row remains;
- reference fork: **6/8** — both its divergences (`whitespace` rank 4 delta
  0.5665, `code`) fall inside; only `tool_xml` unverifiable remains.

The constant change itself belongs in the Strycast harness (to be proposed
with this data); the calibration run and both re-scored logs are recorded
here. Evidence: `evidence/g4-envelope-calibration.json`,
`evidence/g4-compare-ours-q4env.log`, `evidence/g4-compare-fork-q4env.log`.

**Reference fork (live serve arm, same session): 5 of 8 rows pass.** The fork
passes `ascii` (delta 0.0178) but fails `whitespace` at rank **#4** (delta
0.5665) and has two unverifiable rows (`code`, `tool_xml`). Two conclusions:

1. On the Q4 artifact the reference implementation itself does not pass 8/8
   against the independent oracle — G4 on Q4 measures near-tie sensitivity, and
   both binaries sit in the same regime (6/8 vs 5/8).
2. The extension's standing against the oracle is at least as strong as the
   reference's, on the same session, same oracle, same artifact.

Determinism cross-check: the deltas reproduce the 2026-11-06 run exactly (same
build flags, same oracle captures), confirming the option-aligned build is
bit-stable across machine reboots and the oracle baseline is reproducible.

Evidence: `evidence/g4-ours-vs-oracle-fresh.log`,
`evidence/g4-fork-vs-oracle-fresh.log`, raw JSON digests in
`evidence/fresh-run-digests.sha256`.

### GX cross-binary note

Two independent captures per binary are bit-identical (GX self-check PASS for
both the extension and the reference fork), but cross-binary bit-parity is not
achievable: across three differently-built extension binaries the fork-vs-ours
divergence profile changed every time while self-determinism held. Bit-parity
across independently built binaries is therefore declared out of scope; the
gates that carry the quality claim are G4-vs-oracle, G5 distribution and G8.
Evidence: `evidence/gx-determinism-and-parity.log` (2026-11-06 record),
`evidence/gx-self-final.log` (2026-11-07).

### Toolchain caveat (Nix build)

The Nix-built binary (clang-24 / ROCm 10.1 from nixpkgs) registers and serves
correctly but runs ~3x slower than the CMake ROCm 7.2.1 build and diverges on
greedy tokens — different device codegen. The Nix build serves the
"reproducible build + registration" purpose; the 7.2.1 CMake build is the
correct one for gate parity and quality claims. This matches the Strycast
warning that other compilers can break bit-exact checks.

### Snapshot cost

Flint exposes only a monolithic session snapshot, so the component-cache
adapter copies the live KV (proportional to the frontier) on each capture.
Measured `cache_snapshot_ms` ~15.2 s at the 131072-token depth (13 GB payload);
shallow-depth TTFT in the curve is dominated by the same copy, so the curve
reports prefill/decode throughput and treats TTFT as a benchmark cost, not a
correctness signal. No per-row KV access exists in the Flint engine API to make
this incremental.

### Weight placement (v0.1.1, 2026-11-09)

Flint's weight loader allocated every tensor with a bare `hipMalloc`. On APU
machines the device heap is a cap below physical unified memory
(`ttm.pages_limit`), so a small heap cap made the first large tensor fail with
`device allocation failed` and the model never loaded. The loader now follows
the Flash-Next canonical pattern
(`src/models/qwen38_flash_next/kernels/rocm/device_model.cpp`):

1. a measuring pass sums the bytes every allocation requests;
2. `gufo::hip::WeightAllocator` (SDK `experimental/managed_alloc.hpp`) decides
   `kMalloc` vs `kManaged` once, from the heap free at construction;
3. the upload pass allocates through `weights.Allocate()`, which still falls
   back per-call to managed memory on `hipErrorOutOfMemory` — so a wrong
   one-time decision on an unusual machine degrades to slower paging, not a
   load failure.

`hipFree` remains correct for both allocation kinds on ROCm (confirmed against
Gufo's own models).

Validation on the development machine (Ryzen AI Max+ 395, 124 GiB LPDDR5X,
device heap 112 GiB — this machine cannot reproduce the small-heap condition,
so the `kManaged` branch is code-reviewed against the reference
implementation but not yet observed under a constrained heap):

- builds and installs through `gufo extension install` in the official
  runtime image (Gufo 0.32.0, API 0.2.16);
- greedy output identical to the previous module (no regression);
- GX self-determinism: 5 prompts x 2 greedy captures, all bit-identical
  (the `[ModelLoad]` wall-clock line is excluded from the comparison);
- throughput unchanged: pp512 ~2.1-2.2k tok/s, tg128 ~69 tok/s at depth 0.

### Block-sparse attention: `FLINT_SPARSE_ATTN` (validated 2026-11-14)

Long-context prefill uses Quest-style block-sparse attention on the global
(non-sliding-window) layers when `FLINT_SPARSE_ATTN` is set: keys are pooled
per 64-key block into max/min bounds (`PoolKeyBlocksKernel`) and the attention
kernel keeps the top `FLINT_SPARSE_ATTN=<top-blocks>` (default 256) highest
scoring blocks plus sink and local blocks. The code shipped with the fork
lineage and was already wired end to end; it had simply never been exercised.

Measured (runtime image, UD-Q4_K_XL, depth + 512-token prompt + 128
generated):

| depth | pp512 dense | pp512 sparse | tg128 |
| --: | --: | --: | --: |
| 4096 | ~2128 | ~2128 | ~64.5 |
| 131072 | 641 | **1681** | 25.4 |

- **Exactness:** at 4k depth the on/off greedy outputs are bit-identical
  (same md5, correct answer on a 4k-token prompt) — the block selection is
  exact there.
- **Approximation:** beyond ~19k tokens the bounds prune keys the dense path
  would keep, so outputs may differ; at 32k both arms stay coherent and
  answer the needle question correctly, but this is **not** bit-exact and
  must be documented as approximate. Do not use sparse outside acceptance
  of that boundary.
- Decode is unaffected (sparse covers the batched prefill path only; the
  single-token vec path is dense), matching the reference fork.
- Prefill at 131k depth: 2.6x faster; the crossover where sparse wins is not
  yet measured in detail (open item).

### Demand-sized session contexts (v0.2.0, 2026-11-09)

Sessions were created with a hardcoded 8192-token context
(`kDriverContext`), so every prompt, chat and bench request was capped at
8192 total tokens regardless of the model's 262144 native context. The cap
was the extension's own constant, not a driver or hardware limit.

Sessions are now sized to what the request needs (`PickContext`):

- prompt + generation for one-shot prompts, recreated when a later chat
  turn needs more room;
- clamped to the model's native `context_length` from GGUF config;
- clamped to device memory: `Model::FreeDeviceBytes()` (hipMemGetInfo) is
  queried at session creation and the request is halved until
  `Model::SessionBytes` fits within 75% of free — long contexts degrade
  gracefully on small-heap machines instead of failing.

KV cost is linear: 49 layers x 2 x (4 KV heads x 128 head_dim) x 2 B =
~98 KiB/token, i.e. 0.77 GiB at 8k, 3.1 GiB at 32k, 24.6 GiB at 262k.

Measured depth curve (runtime image, depth + 512-token prompt + 128
generated, 1 repetition):

| depth | pp512 tok/s | tg128 tok/s |
| --: | --: | --: |
| 0 | 2252 | 69.5 |
| 8192 | 1988 | 60.6 |
| 32768 | 1421 | 47.9 |
| 131072 | 641 | 25.2 |
| 261503 | 383 | 15.8 |

Previously depths beyond ~6.6k were rejected outright. Short-prompt greedy
output is unchanged (no regression). The 261503 depth is the maximum that
fits the 262144 native context alongside the 512-token prompt and 128
generated tokens; degradation is smooth across the whole range with no
cliff.

## Open / not yet validated

Open after 0.5.0 (full detail in `DEFERRED.md`):

- [ ] A **262144-token request** through serve. Only startup at that context is
      verified; long-context requests are exercised to 130k. No throughput claim
      at 262144 exists.
- [ ] Multi-session **load time under memory pressure** stays spread out (staged
      copy halves the pressured case, 133 s → 64 s). Quote load times only with a
      warmed page cache.
- [ ] Base-session VRAM undercount of ~600-666 MiB in `SessionBytes`; the memory
      gate measures deltas, so absolute claims inherit it.
- [ ] Matrix-core attention as the default is gated on the `DEFERRED.md`
      prerequisites (M1/M2, L1-L4).
- [ ] The `kManaged` weight-placement branch needs confirmation on a machine
      with a small device-heap cap (BIOS-reserved GPU memory or a low
      `ttm.pages_limit`). The per-call OOM fallback bounds the risk, but the
      one-time placement decision has not been observed under a constrained
      heap.

- [ ] Land the Q4 envelope proposal in the Strycast harness (`g4-compare`
      constants: delta <= 0.8, rank <= 4) with the calibration data — the
      measurement is done (see G4 gate notes); this is a harness change, not
      an extension change.
- [ ] Re-capture the component-cache-reuse and reasoning-probe evidence into
      `evidence/` (scripts lost in the 2026-11-07 reboot; claims date to
      2026-11-05 runs on the same source revision).
- [ ] Tokenizer parity gates (G1) against the Strycast in-tree reference.
- [ ] Install into a fresh prefix (runtime closure inventory is done: 178
      paths, MIT top-level, see Nix row).

## Artifacts

Evidence logs live in `docs/evidence/` (digests, sha256):

| File | Digest |
| --- | --- |
| `g4-ours-vs-oracle-fresh.log` | see `fresh-run-digests.sha256` |
| `g4-fork-vs-oracle-fresh.log` | see `fresh-run-digests.sha256` |
| `g5-verdict-fresh.log` | see `fresh-run-digests.sha256` |
| `g8-final-fresh.log` | see `fresh-run-digests.sha256` |
| `gx-self-final.log` | see `fresh-run-digests.sha256` |
| `g4-envelope-calibration.json` | see `fresh-run-digests.sha256` |
| `g4-compare-ours-q4env.log` | see `fresh-run-digests.sha256` |
| `g4-compare-fork-q4env.log` | see `fresh-run-digests.sha256` |
| `fresh-run-digests.sha256` | covers all raw JSONs + logs of the 2026-11-07 run |
| `g8-full.log` | `26fe837c42db3d12f4e60d02863e907daeba8028650832e1bae5cb932bf3dc2e` |
| `g5-verdict.log` | `f14aa5d3cea2af37688d4bcc3662f9512ce58fec55c797f1928cb75445d3abd3` |
| `g4-ours-vs-baseline.log` | `bfd04eac7ba59d11c2f199beb546f805e055fcd49bd53b3d4b58846f644c1e8e` |
| `g4-reference-self-parity.log` | `d6ab16e477bf724338078b89cedfe1a2e10a4adc71db0c488ea00d3d887dcaad` |
| `gx-determinism-and-parity.log` | `d42306d04ba65e1f6804fd3c04885755b781ea79ff48c74a37b2d0b50a6820ef` |
| `depth-q4.jsonl` | `fb7ed2be4bb91630b7bfee93a5aeb727cd63ea9fe4ef6e616561edaef05fb204` |
| `depth-q4-deep.jsonl` | `f5b23a1e6dc5f5e0bd743a1b1f925da26b2a0ee6bd56411312eb09ed21e5d3e9` |
| `depth-q4-summary.json` | `1a0808f28cef08e7d656d77ee2a0eb78f5260c6a96b9eb2f0591dbb1728184b1` |
| `depth-q4-deep-summary.json` | `0ac13c27ab8b486ef87afbd1a12637152e74481b2d2922b0092fa8437cebbf47` |

Raw capture JSONs (`g4-oracle-fresh.json` 12 MB, `g5-*-fresh.json`,
`gx-ours-final-*.json`) stay out of the repository; sha256 digests for the
2026-11-07 run are committed in `fresh-run-digests.sha256`.

## DFlash2 speculative decoding (0.3.0)

Speculation is **opt-in**: `--speculative dflash2 --dflash-model <gguf>` (default
off; the drafter has no default path). Greedy output is
byte-identical to spec-off; sampled output is not guaranteed identical (see
caveat below).

- Validation target for 0.3.0: Gufo main `390639b3`, API 0.3.27 (version
  0.35.0+). 0.4.0 revalidates on v0.36.0 (API 0.3.42); see the 0.4.0 section.
  The 0.3 port adds the required `TextRunnerDescriptor::scheduling` profile
  (`pass_tokens` 8192, `max_layer_groups` 1, `max_yield_decode_width` 1)
  and sets `api_version >= 0.3.0`.
- Environment: extension `0.3.0` (this revision, pending the M6 commit);
  Gufo pin `c40862ff` (v0.32.0), which carries `TextProvider::speculative_defaults`
  (commit `49380168`, API revision 0.2.15). The README's `6cc8a42` pin predates
  that field and cannot build the provider wiring. GPU: gfx1151, ROCm 7.2.1.
  Target `flint-UD-Q4_K_XL.gguf`; drafter `Flint-DFlash2-Q6_K.gguf` unless noted
  (passed as `--dflash-model` to serve, or `--dflash-model` to `flint_spec_gate`).

### Passing checks

| Check | Result | Evidence |
| --- | --- | --- |
| GX (greedy byte-identity, spec-on vs spec-off), depths 0 / 8k / 32k / 131k | 12/12 at each depth | `evidence/dflash-gx-d0.log`, `dflash-gx-d8192.log`, `dflash-gx-d32768.log`, `dflash-gx-d131072.log` |
| Null drafter (no-op speculation, any seed) | 72/72 | `evidence/dflash-null-72of72.log` |
| Settings matrix (sampler knobs, D1 grammar) | 8/8: the 7 sampler/penalty settings identical in the settings run (`dflash-settings-run3.log`); the grammar case passes under the D1 criterion (budget-cut outputs are not evaluated): `violations=0`, `not_evaluated=2` | `evidence/dflash-settings-grammar-d1.log` (grammar rerun, `settings: 1/1 pass`); `evidence/dflash-settings-run3.log` (7 sampler settings pass; the grammar case in that run failed with `violations=2/12` before the D1 fix) |
| Drafter quants, GX 3/3 each | Q6_K 3/3, Q4_K_M 3/3, BF16 3/3 | `evidence/dflash-quant-gx-{Q6_K,Q4_K_M,BF16}.log` |
| Drafter quants, speed (depth 0, temp 0, adaptive, 3 prompts) | accept 0.42-0.44; decode speedup Q6_K 1.263, Q4_K_M 1.345, BF16 1.241 (range 1.24-1.35) | `evidence/dflash-quant-speed-*.log` |
| No regression, spec-off decode | 70.96 / 63.56 / 51.05 / 28.18 t/s at 0 / 8k / 32k / 131k (plan: 71 / 63 / 50 / 28) | `evidence/dflash-speed-d{0,8192,32768,131072}.log` (`decode_tps_off`) |
| Depth curve, adaptive, temp 0 (decode-only speedup) | 1.195 (d0), 1.145 (8k), 1.140 (32k), 1.067 (131k); accept 0.42-0.60 | `evidence/dflash-speed-d*.log` |
| Build + drafter-policy unit test | `flint.draft_policy` pass; gate builds | `ctest -R "^flint.draft_policy$"` |
| Smoke after speculative_defaults wiring (0.3.0) | GX 2/2 byte-identical, 64 tokens | `evidence/dflash-smoke-gx-0.3.0.log` |
| M4 draft policy, temp 0 / 0.7 / 1.0 (depth 0, 192 tokens) | adaptive 1.185 / 0.970 / 0.970 vs fixed 1.024 / 0.850 / 0.827 | PROGRESS.md (M4) |

Adaptive is at least as fast as fixed at every depth and temperature measured.

### Memory

- The hidden ring (~320 MiB) and the drafter weights (Q6_K 336 MB, Q4_K_M 240 MB,
  BF16 811 MB) are in `ResourceClaim` when speculation is on. The per-session
  claim grows by 436 MB (decimal, 1963737088 - 1527529472 bytes); the measured
  second-session growth is the 320 MiB ring.
- **Not passing as an absolute check:** `memory2.log` fails both absolute claimed
  vs measured comparisons (spec-off per-request claim 1527529472 B vs measured 2225848320 B;
  spec-on 1963737088 B vs 2561392640 B). This is the pre-existing base-session undercount
  (~600-666 MiB), not a DFlash2 regression. See `DEFERRED.md`.
  Evidence: `evidence/dflash-memory-postfix.log`, `dflash-memory-prefix.log`.

### Open items

- **Sampled-mode field validation.** Temp > 0 has been measured here only in the
  gate; field use is not validated. At temp 1.0 the M4/M4-follow-up
  adaptive numbers are 0.970 and 0.939, below 1.0x. PROGRESS.md (M4 economics)
  records that the per-cycle append and drafter cost make no fixed draft length
  reach 1.0x at temp 1.0. The plan's "never slower at temp 1.0" acceptance is
  **not met**; temp 1.0 is a documented slowdown of about 3-6%.
- **Cost-ratio table** deferred (drafter vs verify cost per depth).
- **Base-session VRAM undercount** (~600-666 MiB, pre-existing): tracked in
  `DEFERRED.md`, to be audited before release.
- **Depth curve** was measured before the chunking fix (`9506b32`). A post-fix
  spot check at 8192 gives decode speedup 1.26, accept 0.495. A full re-run is not
  done. Whole-request speedup is below 1.0 at depth >= 8k because prefill dominates.

### Opt-in and seed reproducibility

Greedy (`temp 0`) output is byte-identical to spec-off. Sampled output (`temp > 0`)
is **not guaranteed** identical with speculation on: accept/reject resampling
consumes RNG draws differently, so the same seed can produce a different stream.
The sampler distribution is preserved in design (one `Sample` per token), but
exact per-seed reproduction across spec on/off is not promised. Keep speculation
off where seed reproducibility is required.

## Native tool calls and the per-layer row cache (0.4.0)

Validated on Gufo v0.36.0 (`4a7d8c6`, API 0.3.42), gfx1151, ROCm 7.2.1;
extension 0.4.0. Relative to 0.3.1 this release adds native tool calls, turns
the continuation cache into one `kAppendRows` component per layer per K/V
(`payload_layout flint-kv-rows-v2`), makes prefill split-invariant (#6), lets
the drafter attend to history injected after a restore (#8), and releases the
GGUF mapping once the weights are on the device (#9). The K-quant WMMA dot and
the sliding-window key-tile origin were fixed alongside.

### Passing checks

| Check | Result | How |
| --- | --- | --- |
| `flint.tool_template` | 21 golden conversations rendered byte-identical to the pinned Jinja template | `ctest -R '^flint\.tool_template$'` |
| `flint.tool_scan` | complete, typed, malformed and unfinished calls; streamed arguments only grow | `ctest -R '^flint\.tool_scan$'` |
| `flint.prefill_split` | 14 even splits, 0 differing (logits and every layer's K/V); runs in plain `ctest` (41.9 s) and defaults to the Q4 artifact | `ctest -R '^flint\.prefill_split$'` |
| GX greedy byte-identity, spec-on vs spec-off | 3/3 at depths 0, 8k, 32k and 131k on 0.36.0 (and 3/3 at 0, 8k, 32k on the 0.35.0 review tree) | `flint_spec_gate --mode gx --prompts-limit 3 --max-tokens 128` |
| Cache reuse, 24k, RAM and disk | exact bounds `r1 2,390,377,280` / `r3 30,203,008`, restore 607 ms on 0.36.0 (623 ms on 0.35.0), identity `flint-rocm-session-v2:flint-kv-rows-v2` | `gates/cache_reuse.py --cache-disk … --restart --expect-identity …` |
| Cache reuse, 24k, spec on and sparse | PASSED, 0 failed checks each (sparse via `--env FLINT_SPARSE_ATTN=1`) | same gate, `--dflash-model` / `--env` |
| Cache reuse, 60k, RAM | exact: `r1 5,976,456,000` (captures 1), r2 restore 82 ms, r3 capture 10,836,544 | same gate, `--context 65536 --prompt-chars 295000` |
| Cache reuse, 60k, disk restart | restore 59,458 tokens in 1,461 ms, answers identical; the follow-up capture is refused by the 8 GiB cap (`cache_snapshot_bytes=0`) | same gate; see `DEFERRED.md` cap section |
| Cache reuse, 130k, RAM and disk | partial by cap: 63,488 of 128,981 tokens restored in 85 ms, remainder prefilled, answer identical; after a restart the first request is a miss | `--context 131072 --prompt-chars 640000`; cap-aware check |
| Null drafter, temps 0/0.7/1.0 × seeds 1,2 | 72/72 byte-identical | `--mode null --temps 0,0.7,1.0 --seeds 1,2` |
| Cache-on vs cache-off | identical r1, r2 and r3 output at 8,074 and 23,790 tokens, with and without the drafter | `/tmp/opencode/ab_cache_off.py` |
| Memory, second-slot delta | 2/2; claims unchanged from the 0.3.1 build: spec-off `2,437,325,748` claimed / `2,225,848,320` measured, spec-on `2,856,756,148` / `2,645,278,720` | `flint_spec_gate --mode memory` |
| Drafter after a restore | 8,074-token prompt, 128 tokens: cold 56.6, repeat 54.0, follow-up 68.6 t/s, vs `main` 56.5 / 41.5 / 43.5; 23,790 tokens: 60.1 / 49.2 / 57.1 | `gates/cache_reuse.py --max-tokens 128 --dflash-model …` |
| Load memory | RSS after load 2,447 MiB, vs 26,347 MiB before #9; 2 sessions at 262144 use 78,646 MiB of device | `gufo serve llm -c 262144 -j 2 --log-progress` |
| Suite | all 12 `flint.*` tests build and pass on 0.36.0 (`config` and `probe` after the shim fix) | `ctest -R '^flint\.'` |

### Compatibility notes for 0.4.0

- **Cache identity** is `flint-rocm-session-v2` / `flint-kv-rows-v2`. Caches
  written by 0.3.1 (layout `flint-kv-rows-v1`) do not restore; the host treats
  them as a miss and re-prefills. The ring in 0.5.0 renames the layout to
  `flint-kv-rows-window-v1` (the state ABI string is unchanged) and invalidates
  0.4.0 caches the same way.
- **Greedy output can differ from 0.3.1.** Prefill now runs every pass on the
  prefill kernels with even-row checkpoints, and the K-quant WMMA dot uses
  explicit FMAs. Determinism within a build is unchanged, and the
  spec-on == spec-off gate remains exact.
- **The 8 GiB retained-snapshot cap is unchanged.** Gufo 0.36.0 contains the
  linear-time fix (#1319) that makes raising it safe; that change needs its own
  130k A/B and was scheduled for 0.5.0 (0.5.0 closed it as no longer needed:
  the ring keeps both 130k frontiers under the cap).
- **0.36.0 API additions are not used yet:** shared restore
  (`Adapter::BeginSharedRestore`), beside-decode restores on the copy engine,
  session-state declarations, and `TextModelRunner::Idle()`. All are 0.5.0
  candidates; none changes 0.4.0 behaviour.

### Open items in 0.4.0

- Two sessions at 262144 load in 10-187 s because the weight upload copies
  straight out of the memory-mapped artifact and refaults its pages under cache
  pressure; releasing the mapping after upload makes those pages evictable but is
  not the cause, and it is not a stall fix (issue #10). A staged pinned copy,
  measured on `main` at 24.6-25.6 s against 32.9-51.4 s, is expected in 0.5.0.
  One session is ~10 s.
- Sampled mode (`temp > 0`) and the temp-1.0 slowdown caveats from 0.3.0 are
  unchanged.
- Two concurrent requests that declare the same tool name with different
  schemas can mislead the tool scanner (documented in `README.md`).

## Ring KV window and steadier loads (0.5.0)

Validated on Gufo v0.36.0 (`4a7d8c6`, API 0.3.42), gfx1151, ROCm 7.2.1;
extension 0.5.0. Relative to 0.4.0 this release keeps sliding-window layers as
a **ring** in the continuation cache (`payload_layout
flint-kv-rows-window-v1`, `state_abi` unchanged): a window layer retains only
the rows a pass can still read, so a frontier snapshot is a fraction of the
full-row layout, and a 130k frontier fits the 8 GiB retained-snapshot cap with
room for a follow-up. Alongside it: `drafter_parity` starts each prompt from
`Reset()` (a deep rewind is illegal with a ring), `Model::Load` rejects an odd
`prefill_tile` instead of silently producing wrong logits, and weights load
through a pinned staging buffer on four threads (#11). Matrix-core decode
attention (#7) is compiled but **off by default**: the shipped build behaves
like 0.4.0, and flipping `FLINT_MATRIX_ATTENTION` is gated on the `DEFERRED.md`
prerequisites.

### Passing checks

All legs below ran on the release code, built from a clean clone at `58bc87c`
(`.flint-work/rel050`, build `gufo036/build/rel050`); that tree differs from the
tagged release (`v0.5.0`) in docs only, and the registry digest is computed from
a clone at the release commit. Legs marked as reused ran on the earlier battery
on the identical tree (`git diff 64d37ed 58bc87c -- src tests tools gates
*.cpp *.hpp extension.cmake extension.json *.nix` is empty).

| Check | Result | How |
| --- | --- | --- |
| Suite | **15/15** `flint.*` tests pass | `ctest -R '^flint\.'` |
| GX greedy byte-identity, spec-on vs spec-off | 3/3 at depths 0, 8k, 32k and 131k | `--mode gx --depth {0,8192,32768,131072} --prompts-limit 3 --max-tokens 128`; 0 and 32k reused from the identical-tree battery |
| Null drafter, temps 0/0.7/1.0 × seeds 1,2 | **72/72** byte-identical | `--mode null --temps 0,0.7,1.0 --seeds 1,2` |
| Settings matrix | **8/8** pass (grammar `violations=0/12`, budget-cut outputs not evaluated) | `--mode settings` |
| Cache reuse, 24k, RAM / spec-on / sparse | PASSED ×3: `r1 959,071,040 B`, `r2` restores 23,790 in 12.5 / 13.4 / 19.7 ms, answers identical | `gates/cache_reuse.py --context 32768 --prompt-chars 118000 [--dflash-model … \| --env FLINT_SPARSE_ATTN=1]` |
| Cache reuse, 24k, disk restart | PASSED: `r1 959,071,040 B`, restore 267 ms, identity `flint-rocm-session-v2:flint-kv-rows-window-v1` | same gate, `--cache-disk … --restart`; reused from the identical-tree battery |
| Cache reuse, 60k, RAM | PASSED: `r1 1,921,088,320 B`, `r2` restores 59,459 in 25.9 ms, `r3` restores 59,458 and captures 10,836,544 B | `--context 65536 --prompt-chars 295000` |
| Cache reuse, 60k, disk restart | **PASSED** (0.4.0 was cap-refused): `r1 1,921,088,320 B`; after restart `r2` restores 59,458 in 671 ms and captures 1,746,911,808 B; `r3` restores and captures again, 1,750,424,128 B | same gate, `--cache-disk … --restart` |
| Cache reuse, 130k, RAM | PASSED: `r1 3,995,190,656 B`; `r2` restores **all** 128,981 tokens in 50.9 ms; `r3` restores 128,980 and captures 47,864,960 B | `--context 131072 --prompt-chars 640000`; reused from the identical-tree battery |
| Cache reuse, 130k, disk restart | **PASSED** (0.4.0 was a miss): after restart `r2` restores 128,980 of 128,981 tokens from disk in 1,394 ms, `r3` restores and captures 3,776,601,216 B — both frontiers fit the cap (`3.995 + 3.777 GB`) | same gate, `--cache-disk … --restart` |
| Memory, second-slot delta | 2/2; spec-off `2,143,724,468` claimed / `2,074,083,328` measured, spec-on `2,563,154,868` / `2,493,513,728` | `--mode memory`; reused from the identical-tree battery |
| `flint.ops` / `flint.target_adapter` | 2.05 s / 90.1 s, all cases pass | `ctest`; reused from the identical-tree battery |
| Decode bench, default build | tolerance and row-invariance assertions pass | `flint_attn_bench`; reused from the #7 battery on the identical tree, default kernel unchanged from 0.4.0 |
| Capacity at 262144 | 4 sessions admit and load in **9.5 s** using 60.0 GiB (`gpu_device_used_mib=61,491`); 5 in 12.0 s / 68.8 GiB; 6 in 12.5 s / 77.5 GiB; 8 in 14.0 s / 94.9 GiB with 22.6 GiB host available (7 measured once at 41.0 s / 86.2 GiB — the one outlier, in the same memory-pressure regime the staged copy addresses). Per-session request state is about 8.7 GiB, against 26.0 GiB in the full-row layout, so on this 128 GB box eight sessions now fit where 0.4.0 refused a fourth | `rel050-capacity.py --capacity 4,5` plus a 6/7/8 probe with the same loader |
| Load time at 131072, warm cache, 3 reps | one session 8.0 / 8.0 / 8.0 s, 31,141 MiB; two sessions 8.5 / 8.0 / 8.0 s, 36,479 MiB | `rel050-capacity.py`, `-j 1` and `-j 2` |
| 0.4.0 → 0.5.0 disk cache | the 0.4.0 cache (identity line `flint-kv-rows-v2`, valid for its own build: r2 restores 23,790) is a **miss** for 0.5.0: r1 `cache=miss cached_tokens=0 cache_miss_reason=no_checkpoint`, re-prefill, capture `959,071,040 B`; r2 then restores 23,790 in 11.8 ms. The 0.4.0 binary writing it fails the 0.5.0 gate's window-aware r1 bound (`2,390,377,280 B` against ≤`960,719,680 B`) — the layout difference, measured | `gates/cache_reuse.py` with a shared `--cache-disk` directory, one run per binary |
| Greedy output, 0.4.0 vs 0.5.0 | byte-identical on three accept prompts, 128 tokens, temp 0 (588/592/618 B each) | `gufo prompt` with the 0.4.0 and 0.5.0 binaries, same host build |

### Compatibility notes for 0.5.0

- **Cache identity** is `flint-rocm-session-v2` / `flint-kv-rows-window-v1`.
  Caches written by 0.4.0 (`flint-kv-rows-v2`) do not restore; the host treats
  them as a miss and re-prefills (`cache_miss_reason=no_checkpoint` in the
  measured check, with the 0.4.0 cache otherwise valid for 0.4.0 itself).
- **The 8 GiB retained-snapshot cap is unchanged** and is now non-binding at
  130k: the ring retains `3,995,190,656 B` for the 130k frontier and
  `3,776,601,216 B` for its follow-up, so both fit and restart reuse works.
  Raising the cap is no longer needed for long-context reuse and is deferred.
- **Greedy output** is unchanged versus 0.4.0 on short prompts: the 0.4.0 and
  0.5.0 binaries emit byte-identical text on three accept prompts at 128 tokens,
  temp 0. Spec-on equals spec-off within the build at every depth tested, and
  the #11 A/B found greedy output byte-identical to `main` on two prompts (48
  and 160 tokens). No 0.4.0-vs-0.5.0 comparison at 100k+ depth was run.
- **Matrix attention is inert.** The default build compiles the scalar path;
  the `-matrix` layout suffix blocks cross-restore with a non-matrix build in
  both directions.
- **Loads are steadier, not uniform.** The staged copy halves the pressure case
  (133 s → 64 s) for 0.3-0.5 s on a healthy node; the spread itself remains,
  so quote load times only with a warmed page cache.

### Open items in 0.5.0

- The 262144 load spread is mitigated, not eliminated; the old hang remains a
  known unknown (24 loads across two nodes produced none, `DEFERRED.md`).
- Flipping `FLINT_MATRIX_ATTENTION` on by default waits on the `DEFERRED.md`
  prerequisites (M1 setter vs layout, M2 V-zeroing unproven, L1-L4).
- Sampled mode (`temp > 0`) and temp-1.0 caveats from 0.3.0 are unchanged.
- Two concurrent requests that declare the same tool name with different
  schemas can mislead the tool scanner (documented in `README.md`).

## Revalidation on Gufo v0.42.0 (0.5.1)

Validated on Gufo v0.42.0 (`4c07096a292d2ae55860fab8996bac94c3f8f513`, API
**0.3.92**), gfx1151, Nix dev shell in a Docker container (Ubuntu 24.04 base)
with the flake-pinned ROCm 10.1 / HIP Clang 24 toolchain; extension 0.5.1.
Relative to 0.5.0 this is a **compatibility revalidation, no behavior change**:
the 0.36.0 → 0.42.0 migration touches 12 files (+16/−19):

- `EncodedSizeBytes` and `QuantizedBlockElements` moved from `gufo::quant` to
  the public `gufo::core` (GGUF reader); call sites in
  `src/gpu/dflash/dflash_weights.cpp`, `tests/dflash_forward_test.cpp` and
  `tests/gguf_test_shim.hpp` repointed.
- Private source-path includes replaced by public headers, which 0.42 now
  enforces (`sdk-internal-headers`): `src/core/gguf_reader.hpp` →
  `<gufo/ext/gguf_reader.hpp>` (6 files), `src/core/hip/hip_utils.hpp` →
  `<gufo/ext/experimental/hip_utils.hpp>`, `src/cache/ledger.hpp` →
  `<gufo/ext/ledger.hpp>`.
- ADL disambiguation in the vendored quant tier: 0.42 exports
  `gufo::core::QuantizedBlockElements`/`QuantizedRowBytes`, which collided with
  the vendored `gufo::vendor::quant` duplicates on unqualified calls taking a
  `core::GgmlType`; the internal call sites are now qualified.
- `tools/tokenizer_probe.cpp` and `tools/template_probe.cpp` still reference
  removed private paths (`src/models/qwen/tokenizer.hpp`,
  `src/models/flint/chat_template.hpp`); they are not build targets.

Evidence (2026-12-17, this machine):

| Check | Result |
| --- | --- |
| Build (`gpu-test`, `gufo` + 18 Flint targets, HIP Clang 24) | green |
| `ctest -R '^flint\.'` | 15/15 passed (6 CPU; `flint.ops` 6.1 s and `flint.moe_split` 2.6 s on gfx1151) |
| Artifact gates, `FLINT_TARGET=/models/flint-UD-Q6_K_XL.gguf` (36 GB) | 5/5: `target_adapter` 221 s, `engine_snapshot` 64 s, `prefill_split` 63 s, `prefill_split_tile4136` 47 s, `ring_snapshot` 15 s |
| `gufo diagnose --section extensions` | `flint` discovered, provider `available: true`, coexists with 12 in-tree extensions |

Not re-run for 0.5.1: the oracle parity battery (G4/G5/G8/GX against the
pinned llama.cpp b11804 oracle on `flint-UD-Q4_K_XL.gguf`), the DFlash2
drafter gates (no drafter GGUF on this machine) and serve-level long-context
measurements. The artifact gates above ran on `flint-UD-Q6_K_XL.gguf`, a
different quant than the pinned oracle artifact; they validate loader, ring,
snapshot and split invariance, not the Q4_K_XL baseline.

Registry review (gufo-org/gufo-extension#101, francescobozzo) asked for an
honest API floor and a resolution for the no-promise
`gufo/ext/experimental/hip_utils.hpp` dependency. The floor moves to
`>= 0.3.92` (the oldest revision actually built against), and the extension
was additionally built and tested on Gufo main `eef8f48` (API 0.3.115):
build green, `ctest -R '^flint\.'` 15/15 including the five artifact gates on
`flint-UD-Q6_K_XL.gguf`. No exclusive upper bound is declared.

## Flint v1.1 Q4_K_XL evaluation (2026-12-17)

Tested `flint-v1.1-UD-Q4_K_XL.gguf` (25,105,479,424 B, sha256
`22053cd4ac82aeb5b2cef4254e0d729635e0e9741796633788fbb9a06e577d59`) on the
0.42.0 build (extension 0.5.1), gfx1151, Nix dev shell in Docker, with the v1.0
DFlash2 drafter `Flint-DFlash2-Q6_K.gguf`. v1.1 is post-training-only on the v1.0
base (no architecture change); the GGUF schema is identical to v1.0.

### Artifact gates (0.42.0 build)

| Gate | v1.1 result |
| --- | --- |
| `target_adapter` | PASS |
| `ring_snapshot` | PASS |
| `engine_snapshot` | PASS (all 3 legs) |
| `prefill_split` | **FAIL 5/14** — splits 2, 4, 8, 4098, 5998; max \|diff\| 3.90679 |
| `prefill_split_tile4136` | **FAIL 4/14** — splits 2, 4, 8, 5998 |

Single-chunk prefill is bit-identical (`prefill vs append (unsplit): max |diff| 0`).
Control: v1.0 `flint-UD-Q4_K_XL.gguf` passes `prefill_split` 0/14 on the same build.

### DFlash2 (v1.1 target + v1.0 drafter)

12 prompts x 192 tok, temp 0, adaptive: `tps_off 70.565, tps_on 115.496, speedup
1.637, decode_speedup 1.690, accept 0.615`. GX 3/3 byte-identical. Same-conditions
v1.0 A/B: `speedup 1.148, decode_speedup 1.164, accept 0.427`. v1.1 therefore
speculates *better* than v1.0 with the v1.0 drafter — no v1.1-specific drafter is
needed.

### Root cause of the split-prefill divergence

A **router regression**, not an expert-quantization one. At the first MoE layer
(blk.2) v1.1 differs from v1.0 in exactly two tensors:

| component | v1.0 | v1.1 |
| --- | --- | --- |
| `ffn_gate_exps` / `ffn_up_exps` | IQ3_S | Q4_K |
| `ffn_gate_inp` (router) | BF16 | F32 |

The Q4_K switch is a red herring. All routed-expert types share the
`flint_mmq_moe_impl<T>` template, `flint_moe_split` proves iq4_xs / iq3_s / q5_K
row-invariant under the engine tiling knobs, and v1.0 itself carries Q4_K gate/up
experts (blk.5/6) yet passes `prefill_split` 0/14.

The router switch is the cause:

1. `BindHalfFromBf16` builds a half copy only for **BF16** weights, so v1.1's
   **F32** router leaves `router.half_data == nullptr`.
2. `MoePre` then takes the `RouterBf16` branch instead of v1.0's
   `DenseHalfWeightGemm`.
3. `RouterBf16` switches kernels at `n_tokens > 8` — `RouterBf16WideKernel`
   (sequential per-token accumulation) vs `RouterBf16Kernel` (lane-strided +
   `__shfl_xor` tree-reduce). Different accumulation order means last-bit-different
   router logits.
4. `Session::Append` tiles a prefill into `prefill_tile` (default 4096) chunks, so
   any chunk or split segment of **<= 8 tokens** runs `RouterBf16Kernel` while the
   one-call reference runs `RouterBf16WideKernel`, flipping top-k expert selection
   for those rows and diverging K/V and logits.

This predicts the failing even splits exactly — 2, 4, 8 (call 1 <= 8 tok), 4098
(4096 + **2** remainder), 5998 (call 2 = **2** tok) — and the passing ones (10, 16,
..., 4096, 5000, 5990) have no <= 8-token chunk. A bisect confirmed the mechanism on
6, 4100 (4096+**4**), 4104 (4096+**8**), 5992 (**8**), 5994 (**6**), 5996 (**4**),
all of which fail, while 12...4088 pass. v1.0 is immune because its BF16 router uses
`DenseHalfWeightGemm`, which has no n > 8 switch.

Secondary defect: `RouterBf16` reads the F32 router row as packed BF16
(`row_vecs = k/8`, `u.x << 16`), so even unsplit v1.1 routes through mis-decoded
weights. A fix needs either a half copy for the F32 router (extend
`BindHalfFromBf16`) or an F32 router kernel, **and** the `RouterBf16` n > 8 kernel
switch made row-invariant.

**v1.1 Q4_K_XL is not shippable as the `prefill_split` default until this is fixed.**
Single-chunk prefill, ring/snapshot and DFlash2 are unaffected.

### DFlash2 depth curve (v1.1 target + v1.0 drafter)

`flint_spec_gate --mode curve --depths 0,8192,32768,131072 --prompts-limit 6`
(adaptive, temp 0, 192 max-tokens), 2026-12-17. tok/s; `speedup` is whole-request,
`decode_speedup` is decode-only:

| depth | prefill_off | prefill_on | decode_off | decode_on | speedup | decode_speedup | accept | tok_cycle | mean_draft |
| --: | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| 0 | 424 | 411 | 38.6 | 75.5 | 1.901 | 1.954 | 0.700 | 3.89 | 4.13 |
| 8192 | 2262 | 1527 | 36.2 | 47.9 | 0.953 | 1.325 | 0.552 | 2.47 | 2.65 |
| 32768 | 2238 | 1800 | 42.3 | 61.6 | 0.900 | 1.457 | 0.735 | 3.01 | 2.72 |
| 131072 | 1127 | 961 | 20.2 | 28.1 | 0.878 | 1.390 | 0.775 | 3.74 | 3.53 |

v1.1 decode speedup beats the v1.0 historical curve (1.195 / 1.145 / 1.140 / 1.067
at the same depths) at every point, and accept (0.55-0.78) sits above the v1.0
0.42-0.60 band. Whole-request speedup falls below 1.0 at depth >= 8k because
spec-on prefill runs slower than spec-off with the drafter resident and prefill
dominates there — the prefill-dominance regime already noted for 0.3.0, not a v1.1
regression. Decode-only speedup, the metric that matters for speculation, improves
monotonically enough to keep DFlash2 clearly worthwhile on v1.1.
