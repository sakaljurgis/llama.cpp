# P100 branch

This branch is upstream `master` plus the Tesla P100 (sm_60) performance patch set and a
meta-backend fix for `-sm tensor`. It is a private fork branch, not meant for upstream PRs.

Target machine: 2x Tesla P100-PCIE-16GB, CUDA 12.x (CUDA 13 dropped Pascal), `-sm tensor`.
Models in use: Qwen3.8-27B (arch `qwen35`, Q4_K_M / Q6_K), planned Gemma-4 31B (Q4_K_M / Q4_K_XL) and
Qwen4-35B-A3B (arch `qwen4exp`, MoE, UD-Q4_K_M; the reason for the b12974 rebase, brought up on 2026-12-04, plan
item Q4B).

## Sources

| What | Where | Generated against |
|---|---|---|
| Patches 01-30 | https://github.com/shinbunbun/llama-cpp-p100-patches (commit `acd5897`) | tag `b10133` |
| Meta backend graph reuse fix | https://gist.github.com/philpax/5144e0f9417a83e866513de0d7d900a1 | ~`b10000` (2026-07-12) |

Patch rationale, measurements and kill switches: `docs/patches.md` in the patch repo.
Every patch also carries its reasoning in the comments it adds to the source.

## Branch layout

- Base: upstream `master` at `0c3b20525` (tag `b13263`, master of 2026-12-14).
- One commit per patch, subject `p100: NN-name`, in the original numeric order.
  Order matters: several patches touch the same lines and later ones build on earlier ones.
- Commits after the patch series: the meta backend gist, this document, and local patches
  written for this machine with subject `p100x: NN-name`, numbered from 31 so they never collide
  with the upstream patch repo's 01-30 (see "Local patches" below). 09, 22 and 28 are not on the
  branch (deferred, see below); 03, 06 and 08 were dropped (superseded upstream, see below), 24
  and 25 on b12949 (superseded by upstream's in-place recurrent states, see the b12949 rebase section), and
  04 on b12974 (superseded by upstream's flat concat kernel, see the b12974 rebase section), 23 on b13263
  (superseded by upstream's GDN prologue fusion, see the b13263 rebase section).
- Patch 19 includes the float4 pre-add written on 2026-11-12 as `p100x: 19b-pre-add-float4` (section
  19b). It was folded into 19 on b12949; two of its hunks sit in 40 and 46, which introduce the code they
  extend.
- One branch per upstream base, named `p100-b<build>` (`p100-b10133`, `p100-b10630`,
  `p100-b10758`, `p100-b11436`, `p100-b11682`, `p100-b12212`, `p100-b12949`, `p100-b12974`, `p100-b13263`). A rebase starts
  a new branch and leaves the old one untouched, so every build stays available for recovery. This document
  describes `p100-b13263`; what the rebase from `p100-b12974` changed is in "Rebase onto 0c3b20525 (b13263)"
  below.

## Status per patch (against 0c3b20525)

Scope tags are from the patch repo. "Fires" says whether the patch does anything for the
models listed above; inert patches are kept to stay close to the upstream patch set.

| # | Patch | Scope | Status | Fires for our models |
|---:|---|---|---|---|
| 01 | vmad-dp4a-sm60 | sm_60 | clean | yes (all quantized matvec) |
| 02 | mmvq-rows-per-block-sm60 | pre-Turing | moved (b12212, #30517); moved (b12949, #25479 PASCAL_DP4A table, #31268 ORIN table) | yes |
| 04 | concat-non-cont-flat | CUDA | moved (b12949, #33006: context only); **dropped** (b12974, superseded by #33389: upstream's flat kernel, up to ne0 128 where 04 went to 255, see the rebase section) | - |
| 05 | mmvf-f32-pascal | pre-Turing | clean; kill switch since 50 (b12974) | yes (batch 2-8 F32 matvec: MoE routers and qwen35's ssm_alpha/beta at MTP verify, the server's 4-token prompt tail) |
| 07 | mmvq-moe-rows-sm60 | all archs | clean | MoE only |
| 08 | mmvq-mmid-batch-sm60 | pre-Volta | **dropped** (b11682, superseded by #27828, see the rebase section) | MoE only |
| 09 | mmvq-nwarps-small-k-sm60 | pre-Turing | **deferred** (see below) | MoE only |
| 10 | mmvq-q8-1-activation-cache | CUDA | moved (b11682, #30420: initializers only); moved (b12949, #32533: `quantize_row_q8_1_cuda` signature); moved (b13263, #34122: upstream's lookup of q8_1 rows written by RMS_NORM runs first) | yes |
| 11 | penalties-direct | host | clean | yes (CPU sampling with penalties) |
| 12 | mmvq-f16-sm60 | sm_60 | clean | Q4_1 only, inert for K-quants |
| 13 | sampler-prefilter | host | fixed (see below); moved (b11436, #27694) | yes (CPU sampling) |
| 14 | getrows-narrow-rows | CUDA | clean | with 15 |
| 15 | mtp-draft-vocab | model | moved (b11682, #29600); fixed (b12949, #32669: weight scales in `w_scales`); moved (b13263, #29143: only when the GGUF has no `d2t` trim of its own) | off unless `LLAMA_MTP_DRAFT_VOCAB` is set |
| 16 | cpy-fastdiv | CUDA | clean | yes |
| 17 | norm-register-cache | CUDA | moved (b11436, #29393); rewritten (b11682, #28175); rewritten (b12212, #29720: the cache is now in the scalar path only); moved (b12949, #32135: kernel templated on the data type) | since 19b only on rows the #29720 float4 path refuses (Qwen3.8-27B: no scalar norm launch at decode or pp); 19's pre-add norms with `GGML_CUDA_PRE_ADD_SCALAR=1` |
| 18 | fuse-sibling-nodes | CUDA | moved (b11682, #29807); fused L2_NORM refuses ne2/ne3 > 65535; moved (b12949, #33087: fusion code in `fusion.cu`); moved (b13263, #34052: next to `ggml_cuda_try_fuse_hc_weights`) | practically no: the CPY part does not fire at tg, and with MTP it merged the conv-snapshot CPYs that #30878/#31660 replaced on b12212 (0 per verify step, b11682: 48; b12949: 0, the CPY counts per verify step equal stock's); the L2_NORM part is dead on qwen35 since #28068 |
| 19 | fuse-pre-add-rms-norm | CUDA | moved (b11436, #29393); rewritten (b11682, #28175); rewritten (b12212, #29720), then not bit-identical to stock (rebase section) until 19b (2026-11-12, `p100x: 19b-pre-add-float4`: float4 pre-add, bit-identical to stock again); 19b folded in and moved (b12949, #32135, #33087); moved (b13263, #34122: the kernel carries both the pre-add and the q8_1 output) | yes |
| 20 | fuse-add-unary-mul | CUDA (delta-net) | moved (b12949, #33087) | qwen35 |
| 21 | sched-reset-lazy | host | fixed (b12949, #30685: a third per-entry array); moved (b13263, #34398: the one-time init is upstream's own now) | yes |
| 22 | decode-sched-slots | host | **deferred** (see below) | speculative decoding only |
| 23 | fuse-gdn-beta-sigmoid | CUDA (delta-net) | fixed (b11682, #29353); moved (b12949, #31669 GDN replay, #33087); **dropped** (b13263, superseded by #33868: the GDN prologue fusion, which does not fire under `-sm tensor`, see the rebase section) | - |
| 24 | fuse-gdn-state-gather | CUDA (delta-net) | **dropped** (b12949, superseded by #28841/#30139: the states are read in place, see the rebase section) | - |
| 25 | gdn-gather-single-snapshot | CUDA (delta-net) | **dropped** (b12949, with 24) | - |
| 26 | cpy-fused-rows | CUDA | clean | yes |
| 27 | fuse-concat-gather | CUDA (delta-net) | **rewritten** (b12949: the GET_ROWS -> CONCAT fold is gone with 24, the per-row concat stays); moved (b12974: 04's kernel sat in its context; it runs in front of #33389's path, range-diff `=`) | qwen35 at plain decode (dim-0 conv concat, 16-byte rows; 48 x 3.08 us against upstream's 4.27, -0.53% tg without it); not with MTP (the replay concat is along dim 1: 52 `concat_cont` per verify step, as stock) |
| 28 | top-k-partial | CUDA | **deferred** (see below) | GPU sampling only |
| 29 | mmvq-iq3xxs-grid-smem | CUDA | clean | IQ3_XXS only |
| 30 | mmvq-ksigns-smem | CUDA | clean | IQ2/IQ3 only |

"clean" = applied by `git rebase` without conflict. That is not the same as compiled or
measured; see the test checklist. "moved" = conflicted on that rebase and was resolved by hand.
"fixed" = needed a source change on that rebase although it may have merged clean.

The Qwen3.8-27B GGUF ships the MTP head; it is loaded and unused without speculative
decoding. 14, 15 and 22 go live the moment MTP speculative decoding is switched on, so
re-measure then (and revisit 22).

### 09 mmvq-nwarps-small-k-sm60

Conflicts with upstream #26843 (`25ae3a9b3`, "MMVQ nwarps=8 for bs=1 on DGX Spark"), which
rewrote `calc_nwarps`, `calc_launch_params` and the `ncols_dst == 1` launch path that 09 edits.
Re-implementing it means adding a warp-count override for `cc < VOLTA` on top of the new
`launch(small_k_tag, halve_iters_tag)` structure. Measured +1.29% on MoE decode, +0.12% on
dense. Deferred 2026-08-26: no MoE model in use, so nothing to gain. Revisit when one is.

### 13 sampler-prefilter

Applied without conflict but did not compile: upstream #26276 removed
`common_params_sampling::has_logit_bias()` and now builds the logit-bias sampler from
`params.logit_bias` merged with the vocab's suppress tokens. `common_sampler_prefilter_nkeep`
takes the vocab now and repeats that condition, so the prefilter stays off whenever a
logit-bias sampler is in the chain. The clone initializer also copies `pf_nkeep`.

2026-09-07 (plan I1): the prefilter was live for plain chat only. A request that carries `tools`
with `tool_choice` auto gets a lazy grammar from the chat template, and `common_sampler_sample`
skipped the prefilter for every token while a grammar was present (with thinking on it ran only
inside the thinking block). None of the three GGUFs has suppress tokens. Fixed by patch 43.

### 22 decode-sched-slots

Upstream renamed the sampling copy helpers (`copy_tensor_async_ints/floats/candidates` ->
`copy_tensor_async_rows`, #25532). The conflict is the 4 calls in `llama_context::decode`;
resolution is `sched.get()` -> `sched_active()` on the new lines.

Deferred 2026-08-26. The patch only pays off when the decode graph shape changes every step
(MTP speculative decoding: draft graph, then a verify batch of n_draft+1), where upstream's
single cached graph is reused ~14% of the time. Without speculative decoding every decode
step has the same shape and upstream reuse already hits, so the measured +0.97% (4 slots,
+72 MiB VRAM) does not apply. It also adds four `ggml_backend_sched` instances with their own
compute buffers, which is more surface for `-sm tensor`.

Re-measured 2026-09-08 with MTP on (plan item J5): the premise is gone. The MTP draft runs in its
own `llama_context`, so with `p_min = 0` both contexts see a constant ubatch shape and upstream
graph reuse already hits 286 of 289 verify steps at `--spec-draft-n-max 1` and 209 of 211 at 3
(99%), the same rate as without speculation (508 of 512). `LLAMA_GRAPH_REUSE_DISABLE=1` costs
-21.1% / -17.2% with MTP and -25.3% without, i.e. reuse is live in every arm. Leave 22 deferred.

### 03 topk-moe-multirow and 06 mmq-mul-mat-id-sm60 (dropped)

Both superseded upstream between b10630 and b81c99b47, so the commits were dropped on
2026-09-02:

- 03: #27621 (`41ef91f7c`) made the fused topk-moe kernel multi-row (`TOPK_MOE_ROWS_PER_BLOCK`)
  and extended the MoE glu and router fusion past one token, which is what 03 did.
- 06: #26264 (`fc35562ba`) adds the same rule to `ggml_cuda_should_use_mmq` (MMQ for `MUL_MAT_ID`
  only, on `cc >= PASCAL` without native DP4A) plus a separate MMQ tile config for non-DP4A Pascal
  (`mmq-config-pascal-older.cuh`, lower occupancy for Q2_K/Q4_K/Q5_K/Q6_K). The dense `MUL_MAT`
  path is unchanged: dequantize-to-F16 + cuBLAS above 8 columns.

Both were MoE-only and did not fire for the models above. Upstream's versions have not been
measured here.

### 23 fuse-gdn-beta-sigmoid, 24 fuse-gdn-state-gather

Both insert a fusion rule at the top of `ggml_cuda_try_fuse`, where upstream #25952
(`3466812d1`) inserted its MoE weighted-reduction rule (`node->op == GGML_OP_MUL`). Resolved by
keeping upstream's rule first and the patch rule after it; the rules match different ops, so
the order does not matter. Patch content is unchanged (`git range-diff` against the b10630
series shows context-only differences for 23, 24 and 29).

On b11682 both needed source changes after merging clean (#30087 four state columns per warp: 24's
gather indexing; #29353 GDN MMA kernel skipped while 23 or 24 is active), see "Rebase onto f12aaa344
(b11682)". Patch 46 puts the decode GDN kernel back to one column per warp on Pascal.

On b12949 24 was dropped: since #28841/#30139 the GDN reads its state as a view of the cache, so there is
no state GET_ROWS left to fold (see "Rebase onto ee4671584 (b12949)"). 23 was moved into `fusion.cu`
(#33087) and onto the replay kernel of #31669.

On b13263 23 was dropped: #33868 folds the beta SIGMOID, the q/k norms and the gate into the GDN kernel
itself. Under `-sm tensor` neither fusion fires on Qwen4, and upstream's does not fire on the 27B where 23 did
(see "Rebase onto 0c3b20525 (b13263)").

### 28 top-k-partial

Conflicts with upstream #27466 (`f8dbcd618`, "ROCm: add radix TOP_K for long rows"), which
rewrote most of `top-k.cu`; the conflict is one block covering the whole region 28 edits. Only
used with GPU (backend) sampling, which is off here, so deferred on 2026-09-02 instead of
re-implemented. Revisit if GPU sampling is switched on.

## Rebase onto 0c3b20525 (b13263)

2026-12-14: `p100-b12974` (`3013ec057`) rebased onto `0c3b20525` (tag b13263, 289 upstream commits) as
`p100-b13263`. Eleven commits conflicted: 23 was dropped, 10, 15, 18, 19, 21, 31, 37, 40, 42 and 46 were
resolved. The branch has 90 commits. `git range-diff` shows every other commit as `=` or with context-only
changes (12, 27, 32, 33, 48). One clean merge was wrong (46, found in validation and fixed in the commit).

- 23 (`fuse-gdn-beta-sigmoid`): dropped. #33868 (`4f9c6e7bf`) folds the q/k RMS_NORM + SCALE, the gate
  ADD -> SOFTPLUS -> MUL and SIGMOID(beta) into the GDN kernel (`ggml_cuda_try_fuse_gdn_prologue`, matched at
  the RMS_NORM, before 23's rule). `GGML_CUDA_DISABLE_FUSE_GDN_BETA` went with it. Census: the prologue does
  not fire under `-sm tensor` on qwen35 or qwen4exp, with or without MTP: the per-device graph puts the
  alpha/beta MUL_MATs between the q/k norms and the gate ADD, so the pattern never matches. So the beta
  SIGMOID is a separate launch again. Qwen3.8-27B: +48 SIGMOID launches per token per card (+77 us of 39 ms,
  tg128 25.11 against 25.11). Qwen4: no change, 23 did not fire there either. Bringing 23 back for the
  `-sm tensor` case is worth under 0.2% on the 27B; not done.
- 10 (`mmvq.cu`): #34122 (`8d406b03c`) lets RMS_NORM*w write the q8_1 rows of the matmuls that read it
  (`TAG_CONVERT_SCRATCH`, `ggml_cuda_convert_lookup`). Resolved as: upstream's lookup first; on a miss, 10's
  cache, then the per-call quantize. Census: #34122 never fires on either model under `-sm tensor` (every
  `rms_norm_f32` launch has `T_convert = void`, on stock too), so quantize_q8_1 stays at 10's counts: Qwen4
  403 per token per card against stock's 533, the 27B 80 against 497.
- 19, 40, 42, 46 (`norm.cu`): #34122 adds a `T_convert` template parameter and a `rms_norm_convert_dst`
  argument to the kernel, launch helper and dispatch that 19 (pre-add), 40/42 (register cache sizes) and 46
  (`grid_loop`) extend. The kernel carries both. 19's pre-add path asserts that no q8_1 output is asked for: a
  residual norm fused with its ADD writes no q8_1 rows, and its matmuls quantize through 10's cache. No cost,
  since #34122 does not fire under `-sm tensor`. `-o RMS_NORM` 121/121, equal to stock.
- 46 (`gated_delta_net.cu`): merged clean but was wrong. #33868 launches its prologue kernel from
  `launch_gated_delta_net_cols` with the file constant `gdn_cols_per_warp` (4). 46 templates that launcher on
  `cols_per_warp` and sizes the grid with it, so at one column per warp (Pascal, up to 2 tokens, no replay) a
  one-column grid ran the four-column kernel, which wrote into the neighbouring heads' state and output. Fixed
  in 46: the prologue launch takes `cols_per_warp`. Only test-backend-ops (`GDN_PROLOGUE` 9/10, 10/10 with the
  fix at the default, 1 and 4) and `-sm none` / `-sm layer` decodes (garbage on Qwen3.5-9B, an illegal address
  on Qwen4 with layer split) caught it; the production lines never reach the prologue.
- 15 (`qwen35.cpp`, `qwen35moe.cpp`): #29143 (`04b24aa53`) adds a `d2t` draft-vocabulary trim for MTP heads
  that ship one in the GGUF. Upstream's branch runs first; 15's trim only when the GGUF has no `d2t`.
- 18 (`fusion.cu`): #34052 (`e4a2ac751`) added `ggml_cuda_try_fuse_hc_weights` where 18's sibling-fusion
  functions sit; both kept.
- 21 (`ggml-backend.cpp`): #34398 (`2ce91a907`) grows the scheduler in place.
  `ggml_backend_sched_set_graph_size` initialises the per-node arrays at creation and on every grow, so 21's
  one-time memset in `ggml_backend_sched_new` is gone; the lazy reset is unchanged. #33256 (a host weight copy
  per split) merged clean next to 21.
- 31, 37 (`server-context.cpp`): #34101 (`882eca0e0`) thins old checkpoints by the min-step spacing. 31's
  adopt check runs before the thinning; 37 recycles the buffers the new thinning loop erases (its overflow and
  supersede recycles merged clean).
- Other changes that reach the production models: qwen4exp's MTP hidden input normalized over the full
  hc*n_embd width (#33778, `0a069810e`) and `eh_proj` as one matmul (#33702); the hyper-connection fusions
  #34052 and #33707 (Qwen4: 79 SIGMOID and 79 scale launches per token fewer, on stock and on the branch).
- Stock test-backend-ops `-o MUL_MAT` aborts on sm_60 (`GGML_ASSERT(convert_func != nullptr)`: new nvfp4 and
  non-contiguous quantized cases reach cuBLAS without a converter). The branch's default routing does not hit
  it; `GGML_CUDA_MMVQ_MAX_COLS_SM60=8` (so the stock-math set) and 44's forced-chunk check do. Filter for both:
  `-p "^type_a=(?!nvfp4|f8_e4m3).*k_v=0,"`. check6's `fa-shape` uses `ggml_prec_set_acc` now
  (`ggml_flash_attn_ext_set_prec` is gone upstream).

Validation on krk-lab, 2026-12-14 (Opus agent, report `~/p100-opt/r13263/REPORT.md`). Arms: new =
`p100-b13263` before the 46 fix (`d70bfc5ab`), fix = new with it, up = stock `0c3b20525`, prev = the
production code (`p100-b12974`), sw5 = new with the five stock-math switches. Models: the Qwen4-35B-A3B
UD-Q4_K_M production line (`-c 186368`, `-sm tensor`, q8_0 KV, ub 1024, MTP) and Qwen3.8-27B UD-Q6_K
(snapshot 4af51b35).

- Builds: 0 warnings. test-backend-ops 23694/23694 per card with the fix (b12974: 22495; new: 23693, the
  `GDN_PROLOGUE` case). test-llama-archs 608 cases, 3/3 runs. check6: default = the b12949 values, legacy
  mode = stock. Per op, new = up: RMS_NORM, GATED_DELTA_NET, SSM_CONV_STATE, FLASH_ATTN_EXT, CONCAT, and
  MUL_MAT with the filter above (2443). 44's chunk check 2443/2443 at `CHUNK_ROWS` 8, 32, 128 and 1440. A16K
  check: 0 lines.
- Qwen4 against stock: sw5 = up in q4client 7/7 (md5 and acceptance 1025/1991). g2client 8/9: request 3 is a
  chat follow-up served from a restored checkpoint, which 31 decodes as one batch; with
  `LLAMA_SERVER_CKPT_LEGACY=1` added, sw5 = up 9/9 (test checklist). Perplexity (wikitext-2, 20 chunks, F16
  KV) 6.5768 in up, new, sw5 and fix, all 20 chunks equal; q8_0 KV 6.5780 in up and new.
- Qwen4 against prev: q4client 2/7 identical. Upstream changed the model's numerics: stock b13263 against
  stock b12974 (both with the switches) 1/7 identical, perplexity 6.5656 -> 6.5768 (F16 KV; q8_0 6.5697 ->
  6.5780), MTP acceptance on q4client 0.545 -> 0.515 (new and up alike).
- 27B: all arms equal (greedy short and long, perplexity 6.0617, the production line's q4client and g2client
  hashes); MTP smoke sw5 = up 4/4, new = prev 4/4.
- Speed, new against prev. Qwen4 production line 67.5 against 69.0 t/s (-2.0%, stock 56.7): all from the
  acceptance, since a verify step takes 37.37 against 38.05 ms (new 1.8% faster). Qwen4 without MTP (fix,
  llama-bench, 4 loads each): pp512 1071.7 against 1032.9 (+3.8%), tg128 44.11 against 45.76 (-3.6%, up to 5%
  from load to load; stock 42.74, -6.6%), untraced server decode 40.90 against 39.77 (+2.8%). The census has
  fix at -6.1% launches and -1.4% GPU time per token, so the tg128 loss points at host-side cost per token in
  b13263; not investigated. 27B: MTP smoke 48.78 against 48.95 (-0.4%), production line -0.4%, pp2048 472.07
  against 471.04, tg128 25.11 against 25.11.
- VRAM, Qwen4 at `-c 186368`: +8 MiB after load, +12 MiB at the peak (15833 against 15821 MiB per card, 551
  MiB free). The 64k needle is found.
- Checkpoints (31, 37): Qwen4 6 reused / 22 created, as prev; 27B 3 / 21, as prev; 27B follow-ups (J4) 1.170
  against 1.174 s, 16/16. 0 errors in the 36 server logs.
- Follow-up 2026-12-16 (plan item MTPA, 192 prompts instead of 7): the acceptance drop is real but about half as
  large as q4client showed. Two thirds of it is #33778, which patch 51 undoes by default; #33702 has no effect. With 51
  the Qwen4 production line is level with b12974 (section 51).

## Rebase onto 72a780e6a (b12974)

2026-12-04: `p100-b12949` (`3c27ed2a7`) rebased onto `72a780e6a` (tag b12974, 25 upstream commits) as
`p100-b12974`. The reason is #33626, which adds arch `qwen4exp` for Qwen4-35B-A3B, the model production moves
to. Two commits conflicted, both in `concat.cu`: 04 was dropped and 27 resolved. The branch has 78 commits;
`git range-diff` shows every other commit as `=`, 27 included.

- 04 (`concat-non-cont-flat`): #33389 adds `concat_non_cont_flat`, the same one-thread-per-element 1D kernel
  for a non-contiguous CONCAT with a small `dst->ne[0]`, so 04 was dropped (`git rebase --skip`). Upstream
  takes it for `ne0 <= CUDA_CONCAT_BLOCK_SIZE / 2` (128), 04 took it for ne0 < 256. Measured in perf mode
  (dim 0, F32, [3,5120] + n tokens): up to ne0 128 upstream's kernel is 3-5% faster than 04's; at ne0
  129-255 the block-per-row `concat_non_cont` runs instead and is 1.4-2.6x slower (ne0 129: 73.7 against
  29.5 us; ne0 255: 81.4 against 58.5 us). On qwen35 that is the conv concat of a prompt batch of 126-252
  tokens without an MTP replay: pp200 -0.25% (255.90 against 256.53 t/s; per batch per card 48 x 84.3 us
  against 48 x 48.3 us). The production MTP line does not hit it (its replay concat is along dim 1 with
  contiguous operands: `concat_cont`), and neither does plain decode (27). Raising upstream's bound to 255 is
  plan item CW. #33389 also reworked `concat_non_cont`: 10% faster at ne0 256, 20% faster for a dim-1
  non-contiguous b, 1-5% slower for the largest prefill conv shapes ([3,10240] + 4096: 2189 against
  2083 us). pp2048 on the real model is level.
- 27 (`concat.cu`): the conflict was 04's kernel in its context. 27's block (`concat_rows_vec16`,
  `concat_rows_cuda`, `GGML_CUDA_DISABLE_CONCAT_ROWS`) is unchanged and still runs first in `concat_cuda`
  (`sizeof(T) == 4`, dim 0, 16-byte rows), before upstream's flat or non-contiguous path.
- #33626 (qwen4): `qwen4exp` is MoE + delta-net GDN + per-layer token embeddings (`per_layer_token_embd`,
  the "engram" table) + a built-in MTP head. `test-llama-archs` runs it on both cards, on the CPU and through
  the meta backend (`-sm tensor`), and it passes everywhere. Upstream skips its draft-rollback check under
  `-sm tensor`: "TODO: the meta backend aborts with n_rs_seq > 0 (view of permuted tensor not implemented)"
  (`tests/test-llama-archs.cpp`, from #32137; the abort is the `GGML_ABORT` in the view split of
  `ggml-backend-meta.cpp`, which the gist does not touch). So MTP on Qwen4 with `-sm tensor` is untested
  upstream and may abort. The Qwen4 bring-up checks that first (plan item Q4B). Result (2026-12-04): it does
  not abort, on stock or on the branch; the branch aborted elsewhere instead, in the gist's scratch pool (fixed
  by 49).
- #33000 and #33600 (internal ops, `GGML_OP_CUSTOM` in the CUDA backend): no model on the branch uses them
  yet; test-backend-ops grows to 22495 cases per card. #33507: an Inkling 2 kernel. #25584 (a view init that
  was skipped after a buffer-type max_size split, `ggml-backend.cpp`) merged clean next to 21 and the gist.
  The rest is UI, Vulkan, Hexagon, RPC and gguf-py. `ggml-backend-meta.cpp` did not change upstream.

Validation on krk-lab, 2026-12-04 (Opus agent, report `~/p100-opt/r12974/REPORT.md`). Arms: new =
`p100-b12974`, up = stock `72a780e6a`, prev = the production code (`p100-b12949` with the 46 fix,
`~/p100-opt/b12949/fix46/build`), sw4 = new with the four stock-math switches. Model: Qwen3.8-27B UD-Q6_K with
q8_0 KV only, the production line.

- Builds: new and up 0 warnings. test-backend-ops 22495/22495 on each card (b12949: 22438). `-o CONCAT`:
  252/252 in both arms on both cards, per-case lines identical. test-llama-archs 3/3, 604 cases each.
- Greedy: short, up = sw4 (eb037895) and new = prev (3262cfa8, first difference from stock at byte 1548, as on
  b12949); long, all four arms a0fc8e93. Perplexity 6.0869 in up, new and sw4, equal in 20/20 chunks. A16K
  check: 0 lines, raw and chat.
- MTP server smoke (4 requests): new with the four switches equals stock in all 4 (text, predicted tokens and
  acceptance); new equals prev in all 4, two runs each. Peak VRAM per card 15571 MiB (prev the same, stock
  15777).
- Speed, new against prev: pp2048 470.94 vs 471.23 (-0.06%, ranges overlap), tg128 25.07 vs 25.07, MTP smoke
  -0.03% (ratio 0.9997, run-to-run spread 0.00-0.04%). Census: kernel set and counts identical at steady
  decode (1803.6 per eval per card; 27's `concat_rows_vec16` 48 x 3.29 us) and per MTP verify step (2160
  kernels, 90 memcpys; the replay concat is 52 `concat_cont` at 5.60 us).
- Disk: the Q6_K file had dropped out of the page cache (the user's Qwen4 download, then the builds), so the
  agent re-read it once on purpose. One BadCRC link reset during the read (allowed kinds; the link stayed at
  6.0 Gbps), then a 1.2 GB range that was evicted during that same read was read again. 0 disk lines after
  that.

## Rebase onto ee4671584 (b12949)

2026-12-03: `p100-b12212` (`0ed05322c`) rebased onto `ee4671584` (tag b12949, 737 upstream commits) as
`p100-b12949`, then 19b folded into 19. 22 commits conflicted (02, 04, 10, 15, 17, 18, 19, 20, 21, 23, 24,
25, 27, 32, 35, 36, 38, 40, 42, 46, 47 and 19b). 24 and 25 were dropped and 27 was cut down to its per-row
concat. Three merges that applied clean were wrong: 02's removal of `mmvq_two_rows_ncols1` (upstream calls
it again), 15's `build_draft_head` (`output_s` is gone) and the gist (#32983's new lookups). No new commit
was needed. The branch has 76 commits; 53 are `=` in `git range-diff` (the 35 doc commits and 18 of the 41
code commits).

- Fusion (#33087, "move the fusion code out of ggml-cuda.cu"): `ggml_cuda_can_fuse`, `ggml_cuda_try_fuse` and
  the alloc dependencies of graph_optimize moved to the new `fusion.cu`, which exports `ggml_cuda_try_fuse`;
  the `GGML_CUDA_DISABLE_FUSION` check moved to its callers. In 18, 19, 20 and 23 the conflict was the whole
  old fusion block. The rules were moved by hand to the same places relative to upstream's: 23's SIGMOID ->
  GATED_DELTA_NET rule after the MUL_MAT_ID shared-expert and MoE weighted-reduction rules and before the
  GDN -> cpy rule; 18's CPY run, 19's pre-add, 20's ADD -> UNARY -> MUL and 18's L2_NORM run after the
  SSM_SCAN -> cpy rule and before topk-moe. The helpers sit right before `ggml_cuda_try_fuse`, and
  `fusion.cu` includes `cpy.cuh`. Upstream's new Inkling 2 chains run first; they match other ops. #32239
  changed the quantized matvec fusion gate from `cc <= PASCAL` to `cc < VOLTA`; it never fired on the P100
  before either, and 32-35/41 take the call before the fused path.
- 02 (`mmvq.cu`): #25479 adds an `MMVQ_PARAMETERS_PASCAL_DP4A` table for NVIDIA with a highest compiled arch
  of 610-699 (sm_61/62; our sm_60 build stays GENERIC), and #31268 an ORIN table that calls
  `mmvq_two_rows_ncols1`. GENERIC returns 02's 4 rows at one column and keeps 4 at 2-4 columns;
  PASCAL_DP4A and RDNA1 keep upstream's two-row rule. 02 used to remove `mmvq_two_rows_ncols1` as unused;
  that removal merged clean and would not have compiled, so the helper stays. Git had also put 02's 2-4
  column hunk into ORIN's switch; ORIN is upstream's again. GENERIC now means sm_50-60, plus Ampere and
  newer except DGX Spark and Orin.
- 04 (`concat.cu`): context only, next to #33006 (grid y/z capped at 65535 in the non-contiguous kernel).
  04's flat kernel is a 1D grid-stride loop and has no such limit.
- 10 (`mmvq.cu`): #32533 (BF16 src1 for MUL_MAT) changed `quantize_row_q8_1_cuda` to `(x, type_src1, vy,
  ne00, ...)` and dropped `src1_d`; both quantize calls of the cache pass `src1->data, src1->type`. The cache
  key does not include the type; a tensor's type is fixed within a graph and the cache is cleared per graph.
- 15 (`llama-model.h`, `qwen35.cpp`, `qwen35moe.cpp`): #32669 (apply `.scale` tensors automatically) removed
  `model.output_s`/`output_in_s` and the scale argument of `build_lora_mm`; scales are looked up in
  `llama_model::w_scales`. The graph guard `head_s == nullptr` is now `get_weight_scale(head_w) == nullptr &&
  get_input_scale(head_w) == nullptr`. `build_draft_head` in `llama-model.cpp` merged clean but used
  `output_s`; it now declines an LM head with a weight or an input scale (before: weight scale only).
- 17, 19, 40, 42, 46 (`norm.cu`): #32135 (BF16 RMS_NORM) made the kernel `rms_norm_f32<T, block_size, vpt,
  do_vec, do_multiply, do_add, do_scale, T_add>` (x/dst float or bf16), with `rms_norm_load4/store4` in the
  float4 path and `ggml_cuda_cast` in the scalar loop; the launchers and `rms_norm_mul_f32_cuda` are
  templated on the dst type. The patches' template parameters (`do_pre_add`, `max_cache`, `grid_loop`)
  follow `T_add`. #32500's "tune block size" changed only `rms_norm_mul_rope` in `rope.cu`.
  - 17: the cache reads `ggml_cuda_cast<float>(xc[col])` and stores `ggml_cuda_cast<T>(...)`.
  - 19 (with 19b): the pre-add is F32 only (`static_assert`, and the pre-add branch of
    `rms_norm_mul_f32_cuda` under `if constexpr (std::is_same_v<T, float>)`), so no bf16 pre-add kernel is
    instantiated. The float4 prologue replaces upstream's `rms_norm_load4(xc, i)` by the float4 add; the
    squares, reduction, `rsqrtf` and multiply are upstream's code in upstream's order, so 19b's
    bit-identity argument holds. The fusion predicate stays F32 only, while upstream's {RMS_NORM, MUL}
    conditions now also accept BF16.
  - 40, 42: `rms_norm_f32_launch<T, ..., T_add, do_pre_add>`; 46: it takes `const T * x, T * dst`.
  - The fold: 19b's call of the 40 helper in `RMS_NORM_LAUNCH` moved into 40, and the no-loop launch of the
    float4 1024-thread pre-add into 46, the commits that introduce that code. Tip before the fold
    `5342c1d2b`, after it `616c1b623`, `git diff` between them empty; each commit of the group was compiled
    on its own (0 warnings).
- 21 (`ggml-backend.cpp`): #30685 (allow input async copies) added a third per-hash-entry array,
  `hv_tensor_requires_copy`, which `ggml_backend_sched_reset` zeroes with the other two. 21 now also zeroes
  it once in `ggml_backend_sched_new` and clears it per used entry. Its writer (the split-input loop) and its
  two readers go through `hash_id` (find-or-insert), so 21's invariant holds.
- 23 (`gated_delta_net.cu`): #31669 (GDN replay instead of rollback) gives the kernel a `replay` template flag
  and a `gdn_replay_args` parameter (the pending k/v/gate/beta of up to n_rs_seq + 1 tokens, replayed before
  the new ones; the op can also store the new tokens' inputs, fused from 4 CPYs), a `GDN_LAUNCH_N` macro and a
  replay-only MMA launch. `beta_pre/beta_sig` follow the replay arguments, and both MMA branches are skipped
  with the folded sigmoid (MMA never runs on sm_60 anyway). The replay loop reads its betas from the pending
  rows, and the fused store writes the sigmoid value, as the unfused CPY of the SIGMOID output does.
- 24 dropped, superseded by #28841/#30139 ("read recurrent states in place instead of copying"). `build_rs`
  returns a view of the cache when the states are not snapshots (`from_cache`, `llama-graph.cpp:4223-4234`),
  and snapshots are off for qwen35 (`get_rs_snapshots()` is `n_rs_seq != 0 && !rs_replay`, and `rs_replay`
  is set for delta-net models whenever `n_rs_seq > 0`). `qwen35.cpp` builds the SSM state with that
  `build_rs`, so the GDN's state input is a reshape of a view of `ssm_states_all`: the GET_ROWS that 24
  folded has no rows when the states are in place and otherwise only feeds the move CPY. 24's rule cannot
  match any more; its idea, reading the state straight from the cache, is upstream's now. Measured on
  krk-lab (Q4_K_M, nsys census of steady decode, per token per card): no per-layer state gather on the
  branch or on stock. The gather (`k_get_rows_float_vec`, plus the conv rows, fills and large copies) runs
  only in the first two evals of a run, which start from fresh cells, and identically on stock. The GDN
  reads the cache view at 48 x 9.99 us (b12212, with 24's gather inside: 48 x 12.14 us). The port of 24
  that was tried before dropping it is kept in `~/p100-opt/b12949/p24-ported-attempt.diff`.
- 25 dropped with 24 (it only changed 24's index snapshot). Its 48 small device-to-device copies per token
  are gone: 6.8 memcpys per token per card at steady decode (b12212: 58.7; stock b12949: 6.8).
- 27 (`concat.cu`): the GET_ROWS -> CONCAT fold depended on 24's deferral machinery and has nothing left to
  fold: `build_conv_state` concatenates a view of the cache, and the replay conv concat
  (`build_conv_state_replay`) is along dim 1, which the fold never took. Kept: the per-row concat for
  16-byte dst rows (`GGML_CUDA_DISABLE_CONCAT_ROWS`), the only part that ran without the fold, reduced to
  `concat_rows_vec16` (same arithmetic and order). Gone: `GGML_CUDA_DISABLE_FUSE_CONCAT_GATHER`,
  `ggml_cuda_concat_can_fuse_gather` and the deferral in `ggml_cuda_try_fuse`.
- Gist (`ggml-backend-meta.cpp`): applied clean, but #32983 (TP: assign data to a single device) added a
  `GGML_BACKEND_SPLIT_AXIS_NONE` case to memset/set/get/set_async/get_async that looks the shard up with
  `ggml_backend_meta_buffer_simple_tensor(tensor, j)`, which returns nullptr under the gist for every
  tensor that is not statically registered. The grep rule found 5 new callers; they use
  `scratch.get(tensor, j)` now, like the other cases, and the grep lists only the definition and the call in
  `ggml_backend_meta_simple_tensor_ensure` again. 45 applied clean. The other meta changes (#33178, #28898,
  #30685, #31669's split rules for the replay rows, #32126, #32669, #29801) merged clean.
- 32 (`common.cuh`): context only (24/25's members used to follow the q8_1 cache).
- 35 (`mmvq.cu`): #32805 added a VEGA20 branch at the end of `ggml_cuda_should_use_mmvq` where 35 adds its
  GP100 branch; both are kept. The few-row MMQ of #31533 (2-24 columns) is gated on Ampere MMA or AMD WMMA,
  so the sm_60 dispatch still reaches `ggml_cuda_should_use_mmvq`.
- 36, 38 (`fattn-tile.cuh`): #32901 (refactor and deduplicate FA data loading) removed
  `flash_attn_tile_load_tile`, and #33063/#33178 (indexed bias), #32520/#33427 (kv_rows) and #30370 (GCN
  sparse) templated the kernel as `flash_attn_tile<DKQ, DV, ncols1, ncols2, use_logit_softcap,
  bias_indexed, type_K, type_V, use_kv_rows, use_sparse>`. 36 was reimplemented on that: `cfg` is the last
  kernel template parameter, `launch_fattn_tile_one` and `launch_fattn_tile_cfg` carry `type_K, type_V,
  bias_indexed, use_kv_rows`, every `cols_per_block` case goes through `launch_fattn_tile_cfg`, and the
  GQA 6 launches pass `type_K, type_V, false, false` like upstream's other non-indexed launches. The
  `launch_fattn` argument list is unchanged (`nbatch_fa, true, true, false, false, warp_size`). 38's
  tie-break and the FATTN_LOG hunks merged clean; `ntiles_KV` is still computed from `n_kv_cols` (`K->ne[1]`
  without kv_rows). The tile instances are still F16/F16 only.
- 47 (`server-task.cpp`): #32154 (server refactor, `server_slot_sched`) moved `server_prompt_cache` to
  `server-slot-sched.cpp`; the conflict was the whole moved block, and 47's two lines are in
  `server_prompt_cache::alloc` there.
- 19b (`tests/test-backend-ops.cpp`): #31753 (SYCL ADD + RMS_NORM + MUL fusion) added upstream's own
  `test_add_rms_norm_mul` (same op name ADD_RMS_NORM_MUL; its `fusion_test_nodes` also checks the ADD output;
  widths 1020 to 16384). 19b's struct is `test_add_rms_norm_mul_ext` now. Both run, and upstream's cases also
  go through 19 on CUDA.

Checked and unchanged:

- 31, 37 (`server-context.cpp`, 31 upstream commits): `create_checkpoint` is byte-identical between the two
  bases. The restore logic moved into `server_prompt::get_reuse` (#32154) with the same `pos_next`/`n_past`
  arithmetic, so 31's adoption test (`n_tokens`, `pos_min`, `pos_max`) still sees the restored checkpoint, and
  37's recycling is unchanged. The checkpoint still carries `data_spec`, restored with it.
- 05 (`mmvf.cu`): `ggml_cuda_should_use_mmvf` takes `src0` now (#31959, #32533); 05's branch is unchanged.
- 12, 32, 33: the HFMA2 hooks require an F32 src1, so #32533's BF16 src1 never reaches them.
- 14 (`getrows.cu`): #33140 fixed the step of `k_get_rows`; 14's narrow kernel is separate.
- 16, 18, 26 (`cpy.cu`): #28413 (FP8) added branches before the F32 -> F32 one; the F32 dispatch that
  `ggml_cuda_cpy_fused` mirrors is unchanged.
- 11, 13, 43: `common/sampling.cpp` changed only in grammar validation (#32377, #31478); `llama-sampler.cpp`
  only lost the trigger-words API (#30565).
- 44: `ggml_cuda_mul_mat_cublas` gained a BF16 compute type when `prefer_fp32_acc` (#30672), which needs fast
  BF16 hardware: false on sm_60.
- 46 (GDN part): the dispatcher keeps the name `launch_gated_delta_net<KDA, keep_rs_t, replay>`, so upstream's
  macro calls it unchanged; the replay loop is generic in `cols_per_warp`. The validation found one column
  slower inside the replay, so the dispatcher now leaves replays to four columns (section 46).

Upstream changes without a conflict that matter here:

- #28841/#30139 (above): qwen35's recurrent states are read and written in place, no per-layer state
  gather. #31669: with MTP (`n_rs_seq > 0`) the GDN replays the kept tokens instead of restoring snapshots;
  the conv window comes from a per-graph `rs_rep_cols` input and one GET_ROWS per layer, the pending
  k/v/gate/beta are gathered per layer (3 GET_ROWS), and the op stores the new ones (fused CPYs). The MTP
  conv-snapshot index chain of #30878/#31660 (ARANGE + SCALE_BIAS + CAST + SET_ROWS per GDN layer, plan item
  M31660) is not built on qwen35 any more. MTP census (Q6_K q8_0, per verify step per card): 196
  `k_get_rows_float` (3.3 us; 4 per GDN layer), 52 dim-1 `concat_cont` (5.6 us), 48 `cpy_scalar_transpose`
  (4.3 us) and 48 large device-to-device copies, the same on stock. Gone against b12212: the index chain
  (48 each of ARANGE, SCALE, SET_ROWS and CAST) and 25's 48 small copies. Kernels per verify step per card:
  branch 2159, b12212 2151, stock 2580; memcpys 90, 91, 90.
- #31927: the MTP draft reads the target hidden states from a device buffer.
- #32500: RMS_NORM + MUL + MROPE/IMROPE fused (qwen35's attention q/k norms, every 4th layer), stock and
  branch alike. It does not touch 19's predicate: those norms have no residual ADD in front.
- #32135 (BF16 RMS_NORM) and #32533 (BF16 src1 for MUL_MAT): our graphs are F32 there.
- #25479 (PASCAL_DP4A MMVQ table) and #31352 (Pascal DP4A MMQ I tile): sm_61/62 only (highest compiled arch
  >= 610); the P100 keeps GENERIC and the non-DP4A MMQ configuration. Nothing to measure here.
- #32154: server prompt cache and slot scheduling moved to `server-slot-sched.cpp`. #33373 (no re-verify on
  checkpoint replay at temp 0), #30997 (retry the prompt-cache restore after clearing idle slots), #28992
  (skipped prompt-cache lookups).

Validation on krk-lab, 2026-12-03 (Opus agent, report `~/p100-opt/b12949/REPORT.md`). Arms: new =
`p100-b12949`, up = stock `ee4671584`, old = `p100-b12212` (`0ed05322c`, with 19b). The models were read
from the failing data SSD with the link at 3.0 Gbps, under a stop-on-any-new-disk-line rule; no disk error
after 11:17.

- Builds: up and old 0 warnings. `test-llama-archs` new 10/10, up 3/3 (604 tests each).
- check6 (36/38 on the templated tile kernel): new with `GGML_CUDA_FATTN_TILE_LEGACY=1` equals stock in
  22/22 rows to the last digit, and old reproduces b12212's log in 44/44 rows. The patched mode runs at
  old's speed (n_kv 65536: 262.2 vs 261.1 us) and up to 1.42x faster than stock (371.3 us). The harness
  writes the precision op parameter directly, since #29801 removed `ggml_flash_attn_ext_set_prec`.
- Registers equal old: float4 pre-add 40 (loop 48), scalar pre-add 32 (loop 56); 36's P100 tile
  configuration 128/128/80/96 (old 128/128/79/96).
- Q4_K_M greedy: short, all 7 arms equal stock (769b6847). Long: up = sw3 (the stock-math set)
  = 89b1c355; new = old = 5f8aab84, b12212's text, also with `GGML_CUDA_NORM_CACHE_LEGACY=1`,
  `GGML_CUDA_NORM_GRID_LOOP=1` or `GGML_CUDA_PRE_ADD_SCALAR=1`, and with the set's tile or GDN switch
  alone. It first differs from stock at generated token ~70, a near tie: the set's F16_K switch alone
  gives a third text (13ced6da).
  Perplexity (Q4_K_M, F16 cache, 20 chunks): up 6.0681, new 6.0681 equal to up in 20/20 chunks, sw3 20/20,
  old 6.0663 (the b12212 reference). A16K check: 0 lines, raw and chat.
- Kernel census, Q4_K_M steady decode (evals 2-32 of `llama-bench -n 32`), per token per card: new 1698.6
  kernels and 28.82 ms, old 1730.6 and 28.99 ms, up 2084.5 and 42.53 ms. 19 fires 128 times (float4
  pre-add 6.64 us, no stray ADD), 20 48, 23 leaves 0 SIGMOIDs, 27's `concat_rows_vec16` 48 x 3.08 us. No
  tensor gets the new `AXIS_NONE` split (META_DEBUG).
- Q4_K_M bench (`llama-bench -r 5`, two passes, median of 10), new vs old: pp512 +0.21%, pp2048 +0.34%,
  tg128 +1.14% (33.67 vs 33.29), tg128 at depth 16384 +1.06%; tg128 against stock +45.2%. Kernel time at
  steady decode -167 us per token per card: the in-place GDN -106 us, #32500's RMS_NORM + MUL + MROPE
  fusion -49 us (32 launches), tile FA and its combine -39 us; 25's 48 copies gone. Knobs at tg128, each
  beyond the spread: `GGML_CUDA_GDN_COLS_PER_WARP=4` -0.53%, `GGML_CUDA_DISABLE_FUSE_GDN_BETA=1` -0.45%,
  `GGML_CUDA_DISABLE_CONCAT_ROWS=1` -0.53%. So 46, 23 and 27 still pay at plain decode.
- Server j6 chain (Q4_K_M, 23.5k-token chat, 36 follow-ups and the edit cases): follow-up prompt time new
  421.3 ms, old 421.7, up 1447.2, the checkpoint legacy switches 588.0. Fresh checkpoint 102.6 ms (47's
  prefault), edit cases equal old, 0 asserts. The 53k gist prefix-hit shape: no assert, follow-ups
  439.7 ms.
- Q6_K with q8_0 cache: long greedy, all 7 arms equal stock (a0fc8e93). Short: new = old (3262cfa8, as on
  b12212), sw3 = stock (eb037895). Perplexity 6.0869, equal to stock in 20/20 chunks (b12212: 6.0940).
  A16K check: 0 lines.
- Q6_K q8_0 bench, new vs old: pp2048 +0.70% (471.36 vs 468.13), tg128 +0.68% (25.06 vs 24.89), against
  stock +27.1%; the GDN knob is level at this tg (25.08). Gemma 4 31B: pp2048 +1.1% (398.05 vs 393.70),
  tg128 +0.44% (29.73 vs 29.60), 1.57x stock (18.95).
- MTP production line (Q6_K, q8_0 cache, draft-mtp; the 4-request smoke, t/s of the three requests with
  identical text and acceptance in every arm): new 53.18 / 48.41 / 54.39, b12212 53.89 / 49.17 / 55.40
  (-1.3% to -1.8%), new with `GGML_CUDA_GDN_COLS_PER_WARP=4` 53.67 / 48.86 / 54.93. Acceptance is identical
  in all arms. The census shows why: inside #31669's replay loop, 46's one-column GDN takes 30.83 us per
  launch against 22.15 us with four columns (48 per verify step per card). 23 off changes nothing
  (53.16 / 48.42 / 54.40). Fixed in 46 the same day (one column only without a replay, section 46): +0.91%
  (53.56 / 48.82 / 54.90), the texts and acceptance of the four-column knob; the gap to b12212 is -0.70%
  (upstream's replay gathers, plan item RG). Stock b12949 on the same line: 40.91 / 38.62 / 41.42, so the
  branch is 26-33% faster there.
- MTP outputs: in `llama-speculative-simple` the fixed branch with the stock-math set equals stock. In
  `llama-server` with draft-mtp it does not: request 1 gets another text, request 2 the same text with
  other acceptance (60/75 vs 61/72), with and without the fix (two runs each; stock three runs, stable).
  Something outside the three switches changes the server's MTP path (plan item SW3S). Resolved 2026-12-04:
  patch 35. The server's first prompt batch of n-4 tokens is 21-27 columns in this smoke, and 35 runs it on
  chunked MMVQ where stock dequantizes for cuBLAS. With `GGML_CUDA_MMVQ_MAX_COLS_SM60=8` added, all 4 requests
  equal stock (change log 2026-12-04).
- Gemma 4 31B (gotcha 31): `GGML_A16K_CHECK=1` raw sample and a 64-token chat greedy sample equal stock and
  the stock-math set, 0 `a16k_check` lines.
- Memory: 218 MiB less per card than b12212 at load (15567 vs 15785 MiB), after a 2-turn chat (15795 vs
  16013), and at the 139.5k fill (15969, b12212 16187). Deep fill: 139472-token prompt in 677.5 s
  (205.9 t/s, as on b12212), two prefix-hit follow-ups clean.
- Prompt cache: 6 continuations equal their cold controls, 0 asserts, save median 268.7 ms. Slot
  save/restore round trip with the draft state: the continuation equals the reference. `--load-mode dio`:
  same outputs as mmap; the cold load took 102.7 s at the disk's 3.0 Gbps (b12212: 87 s at 6 Gbps).

## Rebase onto d78f4255d (b12212)

2026-11-09: `p100-b11682` rebased onto `d78f4255d` (tag b12212, 530 upstream commits) as `p100-b12212`.
Nine commits conflicted (02, 17, 19, the gist, 31, 37, 40, 42, 46). In 31 and 37 hunks that merged clean
would not have compiled against the new checkpoint type. The 02 resolution left an upstream helper
unused (CUDA warning #177-D), so the commit now removes it. Nothing was dropped. 60 of the 70 commits
are `=` in `git range-diff`. 15 differs in context only: #31733 changed the `graph_mtp` constructor to
`graph_mtp(const llm_graph_params &)`, `model` is a member now, and the patch's `model.output` resolves
to it.

- 02 (`mmvq.cu`): #30517 (faster MMVQ for low-bit types) rewrote the `ncols_dst == 1` case of
  `calc_rows_per_block`, which now also takes the type. It has GB10 at 2 rows for IQ2_S/IQ3_S, GENERIC at
  2 rows for Q1_0/Q2_K/Q3_K/IQ1_S/IQ1_M (`mmvq_two_rows_ncols1`), and 1 row otherwise. Resolution:
  upstream's GB10 branch is kept, GENERIC returns 02's 4 for every type (which covers upstream's 2 for
  the low-bit types), and Turing/GCN keep 1. `mmvq_two_rows_ncols1` had no other caller, so the commit
  removes it. As before, GENERIC means pre-Volta, plus Ampere and newer except DGX Spark. Our models use
  none of the low-bit types, where #30517 measured 2 rows (on newer GPUs, not on Pascal).
- 17, 19, 40, 42, 46 (`norm.cu`): #29720 added a float4 path to `rms_norm_f32`
  (`template <block_size, vpt, do_vec, do_multiply, do_add, do_scale>`). A new `rms_norm_f32_dispatch`
  and its `RMS_NORM_LAUNCH` macro pick 32/128/256/512/1024 threads from ncols/4 and keep up to `vpt` = 4
  float4 per thread in registers (rows up to 16384). That happens when ncols % 4 == 0, x/dst/mul/add are
  16-byte aligned, and mul/add are not broadcast along the row. Otherwise the old scalar loop runs with
  256 or 1024 threads. `rms_norm_f32_cuda` and `rms_norm_mul_f32_cuda` now take `ggml_tensor *`. The
  float4 path is a register cache of its own: on the rows it takes, it does what 17/40/42 did, in the
  branch and in stock alike. The norm group was rebuilt as a whole, and each commit compiled on its own
  with the build's flags (0 warnings):
  - 17: the cache sits in the scalar branch only (`do_cache = block_size >= 1024 && !do_vec`). The
    l2_norm part is unchanged (#29720 does not touch `l2_norm_f32`).
  - 19: `do_pre_add` and `pre_a/pre_b/pre_dst` are appended after upstream's parameters. The prologue
    exists in the scalar path only (`static_assert(!do_pre_add || !do_vec)`). The pre-add branch of
    `rms_norm_mul_f32_cuda` bypasses `rms_norm_f32_dispatch` and launches the scalar kernel directly
    (`<256>` below 1024 columns, `<1024>` from 1024 up). That is the b11682 kernel, with its cache and its
    summation order. `RMS_NORM_LAUNCH` passes `nullptr` for the three pre-add pointers;
    `ggml_cuda_op_rms_norm_fused_pre_add` passes the tensors (`rms_norm_src`, `mul_src`). The predicate in
    `ggml-cuda.cu` merged clean, and the upstream {RMS_NORM, MUL} conditions it mirrors did not change.
  - 40, 42: `max_cache` is again a template parameter after `do_pre_add`. `rms_norm_f32_launch_1024`
    became `rms_norm_f32_launch<block_size, vpt, do_vec, ...>`, which `RMS_NORM_LAUNCH` and the pre-add
    launch call. It picks max_cache 6 (4 with `GGML_CUDA_NORM_CACHE_LEGACY=1`) for the scalar `<1024>`
    instantiations only, and launches every other instantiation unchanged.
  - 46: `grid_loop` is the last template parameter. `rms_norm_f32_launch` takes the no-loop variant for
    the scalar 1024-thread instantiations unless grid y/z were clamped or `GGML_CUDA_NORM_GRID_LOOP=1` is
    set (registers on sm_60 without / with the loop: scalar pre-add `<1024>` max_cache 6: 32 / 56). Every
    other instantiation loops, as upstream does: the 32-512 thread ones (as the 256-thread one did on
    b11682) and the two float4 1024-thread ones, which are new on this base. The rebase first gave the
    float4 ones the no-loop variant too (32 / 48 and 31 / 42 registers). That measured slower on Gemma 4:
    tg128 29.58 vs 29.62 t/s (-0.14%, spreads separate; RMS_NORM+MUL 5.56 vs 5.36 us and RMS_NORM+MUL+ADD
    7.42 vs 7.18 us per launch, 240 launches per token). Neither pp nor Qwen (one float4 launch per token)
    gained from it, so it was taken back on 2026-11-10 before the branch was published. The scalar part
    stays justified: forcing the loop there costs Qwen 0.24-0.38% tg (pre-add 9.85 vs 9.11 us).
  - Numerics, new on this base (fixed by 19b on 2026-11-12): stock b12212 runs the ADD, then RMS_NORM+MUL on the float4 path (the
    5120- and 5376-wide rows qualify). The float4 path adds the squares in a different order from the
    scalar loop, and 19 still uses the scalar order. So with 19 on, the branch is no longer
    bit-identical to stock at the per-token norms; on b11682 both ran the same scalar loop. Greedy
    comparisons against stock need `GGML_CUDA_DISABLE_FUSE_PRE_ADD=1` (the RMS_NORM+MUL is then
    upstream's float4 launch).
  - 19 kept on (the user's decision, 2026-11-10). Measured against 19 off, median of 10: pp512 +0.29%,
    pp2048 +0.39% (Q4_K_M) / +0.44% (Q6_K q8_0); tg128 Q4_K_M +0.03% (inside the spread), at depth 16384
    -0.16%, Q6_K q8_0 -0.16%; Gemma 4 is not affected (one pre-add per token). At decode the fused scalar
    kernel takes 9.11 us against 3.14 + 5.55 us for stock's ADD + float4 pair, but saves 128 launches
    per token per card. Greedy output is identical either way (4/4). Perplexity: Q4_K_M F16 equal to four
    decimals; Q6_K q8_0 6.0782 with 19, 6.0940 without, the latter equal to stock in every chunk, so 19
    is the only numerical difference left in prompt processing. A float4 pre-add in upstream's summation
    order was the plan's item 19b. Done on 2026-11-12 (section 19b): bit-identical to stock, 6.75 us per
    pre-add, tg +1.27%.
- Gist (`ggml-backend-meta.cpp`): #30499 (GLM-5.3 next) added `ggml_backend_meta_inner_extent` and
  `ggml_backend_meta_view_slab_dim` where the gist adds `ggml_backend_meta_simple_tensor_ensure` and the
  scratch pools. Both are kept, upstream's first. #31447 raised the buffer-owned compute containers to
  at least 256 views (`compute_headroom_min`). The gist has no buffer-owned compute containers (it uses
  the per-backend `stc_compute[2]`, 64k tensors each, reset at every rebuild), so the gist side is kept
  and #31447 has nothing to apply to. The other meta changes (#30878, #30881 with NULL batched-copy
  hooks for the meta buffer, #31081, #30640, #30861) are split-state logic and merged clean. The grep
  rule still holds (the definition plus the call inside `ggml_backend_meta_simple_tensor_ensure`), and
  45 applied clean.
- 31 (`server-context.cpp`): #30137 made the checkpoint list
  `std::list<std::shared_ptr<const common_prompt_checkpoint>>`, shared with the prompt cache ("a
  checkpoint does not change after it is created"). The conflicts were the two
  `checkpoints.back().n_tokens` -> `->` changes. The adoption hunk in `create_checkpoint` merged clean
  but would not compile (`cur.n_tokens` on a shared_ptr, `cur.id_task = ...` on a const object). It now
  takes `*std::const_pointer_cast<common_prompt_checkpoint>(checkpoints.back())` and updates `id_task`
  only, never the state data. Every checkpoint is created by `std::make_shared<common_prompt_checkpoint>()`
  (`create_checkpoint`, `load_slot_checkpoints`), so the objects are not const and the cast is defined.
  Side effect: if a prompt-cache entry shares the checkpoint, it sees the new `id_task` too. `id_task`
  does two things only: it exempts a checkpoint from the creating task's min-step eviction, and -1 marks
  a checkpoint restored from a slot file (a failed restore of a checkpoint other than -1 aborts instead
  of falling back). An adopted checkpoint has just been restored successfully, so neither is affected.
- 37 (`server-context.cpp`): the same type change. The conflict was the superseding loop
  (`it->` -> `(*it)->`). `checkpoint_recycle` merged clean but took `common_prompt_checkpoint &`. It now
  takes the shared_ptr and recycles only at `use_count() == 1`, i.e. when the slot holds the last
  reference; a checkpoint the prompt cache still shares keeps its buffer. It casts away const like 31,
  and the call sites are unchanged. #30137 also gives the checkpoint data a no-init allocator
  (`common_state_data`), so a fresh buffer is no longer zero-filled. The page faults on first touch (now
  during the device-to-host copy) and the free remain. That first touch inside the pageable copy turned
  out slower than the zero-fill it replaced: a fresh 149.6 MiB checkpoint takes 173-182 ms against
  104-108 ms on b11682, and a recycled one (37) 93-99 ms. So while the checkpoint list fills (the first
  ~28 follow-ups of a chat), every follow-up paid about +75 ms (j6 chain: 500.5 ms prompt phase against
  426.4 on `p100-b11682`). Stock pays the same (1291 -> 1449 ms with its 3 creations per follow-up). New
  local patch 47 zero-fills fresh state buffers again.

Checked and unchanged (clean merges in the areas that broke before):

- 36's `launch_fattn` call: the parameter list is the same as on b11682 (`..., nbatch_fa, need_f16_K,
  need_f16_V, stream_k, use_sparse, warp_size = WARP_SIZE, async_kv_preload = false`). 36 passes
  `nbatch_fa, true, true, false, false, warp_size`, the same as upstream's own tile launches. #29510
  (`flash_attn_ext_rows`) adds `kv_rows` (src[5]) and a `KV_rows` kernel argument. TILE ignores that
  argument, and `ggml_cuda_get_best_fattn_kernel` returns MMA or NONE whenever kv_rows is set, so the
  TILE paths of 36/38 never get it. 38's tie-break uses `ntiles_KV`, which is now computed from
  `n_kv_cols` (= `K->ne[1]` without kv_rows). #30572 changed the tile kernel's unchecked-loop bound from
  `<` to `<=` (one more iteration without bounds checks when the length is exact; same math).
- 24, 25, 27, 46 (GDN): `gated_delta_net.cu/.cuh` have no upstream commit in f12aaa344..d78f4255d, so the
  files are byte-identical to the b11682 branch, and the GDN op API in `ggml.h` is unchanged.
  `build_conv_state` still does GET_ROWS -> reshape -> CONCAT, which 27 folds; `concat.cu`, `getrows.cu`
  and `cpy.cu` are unchanged upstream.
- 23, 24 at the top of `ggml_cuda_try_fuse`: upstream's MUL_MAT_ID shared-expert rule and the MoE
  weighted-reduction rule come first; they match other ops.
- 21: the new scheduler prefetch (#30966) reads `tensor_backend_id`/`tensor_copy` through `hash_id`
  (find-or-insert, which marks the entry used), so 21's invariant (every touched entry is flagged in the
  used bitmap) holds.
- 44: in `ggml_cuda_mul_mat_cublas_impl` upstream only added RDNA4_M to `prefer_f32_output`.
- 10, 32 (`common.cuh`): the cache members merged clean next to #30804's `ggml_cuda_graph` change. CUDA
  graphs stay off on cc < Volta, so #30804's chunked graphs, #30662 and #26771 never run on the P100.
- 13, 43: `common/sampling.cpp` has no upstream change.
- 29, 30: their `vecdotq.cuh` hunks are in the IQ2/IQ3 functions and right after `vec_dot_q6_K_q8_1`,
  whose body #30517 changed but not its end.
- 35: the thresholds are unchanged, but #30517 moved the int8 MMVQ of Q2_K/Q3_K/Q6_K to VDR 2.
  `A8_MAX_COLS_INT8` (measured on Q3_K) and the Q6_K int8 fallback (only with
  `GGML_CUDA_DISABLE_MMVQ_F16_K=1`) now run on a different kernel. The HFMA2 path of 33/41 is unchanged.
  Not retuned.

Upstream changes without a conflict that matter here:

- #29720 (above): plain RMS_NORM launches (with MUL, ADD or SCALE folded in) on the 5120/5376-wide rows
  run on the float4 path, in the branch and in stock. The per-token pre-add norms stay on the scalar
  kernel (19).
- Checkpoints and server: #30137 (above); #30666 also erases checkpoints with `n_tokens > n_prefix`
  after a restore; #31350 uses the spec checkpoint when `n_draft > n_rs_seq` (was `n_rollback`); #30141
  saves and restores the MTP hidden state with the checkpoint's speculative data; #30779 visits parent
  slots before child slots.
- MTP: #30878 and #31660 write the rollback conv snapshots as one SET_ROWS per GDN layer instead of K
  CPYs, with the slot order built per layer on the device (ARANGE + SCALE_BIAS + CAST to I32). 18's
  CPY merging fired on exactly those CPYs (48 `cpy_rows_fused` per verify step on b11682) and no longer
  fires with MTP (0). The replacement is 4 launches per GDN layer, so an MTP verify step (width 3) runs
  2151.2 kernels per card against 2011.2 on `p100-b11682` at equal kernel time (65.88 vs 65.96 ms). MTP
  chat on the production line is 0.3% slower than `p100-b11682` at equal acceptance and identical text,
  although plain decode is 0.5% faster on that model. The index the chain builds is the same for all 48
  GDN layers of a step, which is fusion potential (plan, deferred code items).
- #29510, flash attention over K/V rows for a unified KV cache: the P100 has no kernel for it (MMA
  only). `llama_context` probes it (`auto_fkvr`) and logs "Flash Attention over K/V rows not supported, set
  to disabled" under `-sm tensor`, `-sm layer` and `--parallel 2`. With the production line's
  `--parallel 1` the KV cache is not unified, and the probe does not run at all.
- #30517 (int8 VDR 2 for Q2_K/Q3_K/Q6_K) and #31247 (q8_1 correction sum in `quantize.cu`) change int8
  MMVQ numerics. The branch equals stock with the switch set; the perplexity references move with the
  base.
- #30541 fixes the on-device state copy sizes for quantized KV caches, which matters for the q8_0 KV
  production line (C9: slot save/restore, prompt cache).
- #31851 asks for GGML_PREC_BF16 on the non-FA KQ and the GLM4 projections; on sm_60 cuBLAS still
  computes them in F32. Production runs `-fa on`.
- #31401 adds Gemma 4 to `test-llama-archs` (more meta-backend coverage). #31394 and #31356 touch Gemma 4
  graph building, hence the gotcha-31 run on Gemma 4 31B (`GGML_A16K_CHECK=1` plus a chat greedy sample).
- #30966 (MoE cache) also added a general scheduler prefetch: inputs of the next split that the current
  split's backend computed earlier and that go to a host buffer are copied before the current split
  runs. It changes copies at GPU -> CPU split boundaries only, so it is not expected to matter for the
  all-GPU production line; noted because it is scheduler code next to 21.
- MoE only: #31679 (still `MMVQ_MAX_BATCH_SIZE` for MUL_MAT_ID on an sm_60 build), #31188, #29181,
  #31288, #31005, #31047. Turing and newer only: #29948, #31296 (MMQ gate/up fusion). HIP only:
  #31373, #29927, #30915.

New local patch 47 takes back the checkpoint cost of #30137 (section 47). Validation on krk-lab is in the
change log (2026-11-10). Patch 48 (2026-11-11, section 48) puts the large state buffers in huge pages.

## Rebase onto f12aaa344 (b11682)

2026-10-16: `p100-b11436` rebased onto `f12aaa344` (tag b11682, 243 upstream commits) as `p100-b11682`.
Seven commits conflicted, two more merged clean but were wrong or unsafe, one was dropped:

- 10, 32 (`common.cuh`): #30420 turned the stream/cuBLAS array initializers into `= {}`; the patches'
  cache members stay in front of them.
- 15 (`llama-model.cpp`): #29600 (Prism Hadamard weights) added `load_tensors_hadamard()` where the
  patch calls `build_draft_head()`; both run, Hadamard first. `build_draft_head` now also declines a
  Hadamard-folded LM head (`hdmd.rot` has `output`), because its draft path multiplies with
  `ggml_mul_mat` directly and would skip the activation transform.
- 17, 19, 40, 42 (`norm.cu`): #28175 moved the body of `rms_norm_f32` and `l2_norm_f32` into a
  grid-stride loop over channel and sample (grid y/z clamped to 65535, `nchannels`/`nsamples` are kernel
  arguments now, `__syncthreads()` after every iteration). The register cache (17, 40, 42) and the
  pre-add prologue (19) were rewritten inside that loop with per-iteration pointers (`xc`, `dstc`,
  `mulc`, `addc`, `pre_ac`, `pre_bc`, `pre_dstc`); the launch sites of 19 and 40 pass the two new
  arguments and use the clamped grid. Same arithmetic, same order. The loop costs decode speed on
  sm_60 (registers 30-32 -> 39-56 in the 1024-thread kernels); patch 46 runs it only when the grid
  was clamped.
- 18: #29807 put an SSM_SCAN -> CPY fusion where 18 adds its CPY / L2_NORM run merging; both kept
  (different ops). 18's fused L2_NORM launch does not loop over excess channels like the new
  `l2_norm_f32`, so `ggml_cuda_l2_norm_fused` now returns false for ne2 or ne3 > 65535.
- 44 (`ggml-cuda.cu`): #29442 chunks F32-compute F16/BF16 src0 above 512 MiB in the caller and passes
  non-contiguous dst views, with `ldc = nb1/sizeof(float)` as the GEMM leading dimension. 44's row-chunk
  loop runs inside the impl and now uses `ldc` instead of `ne0`; the two compose (upstream's outer split
  only for F32 compute, 44's for any compute type above `GGML_CUDA_CUBLAS_CHUNK_MB`).
- 24 (`gated_delta_net.cu`), merged clean and wrong: #30087 gives each warp four state columns
  (`lanes_per_col = warp_size/4`, `rows_per_lane = S_v/lanes_per_col`, row `i = r*lanes_per_col +
  lane_in_col`). 24's fused GET_ROWS gather still read `i = r*warp_size + lane`: out of the column's
  bounds and the wrong rows. Fixed to the new indexing. This is the decode path at `--parallel 1`.
  The four-column kernel with the folded gather is also slower at decode on sm_60 (16.6 vs 11.9 us
  per call); patch 46 uses one column per warp there.
- 23, 24: #29353 added a chunked GDN MMA kernel that the op tries first. It does not know 23's folded
  sigmoid or 24's folded gather, so the impl skips it when either is active. It only runs on Ampere
  GA10x, Ada, Blackwell and DGX Spark, never on sm_60: no P100 gain from #29353, and the guard only
  matters for the branch on newer cards.
- 08 dropped: #27828 returns `MMVQ_MAX_BATCH_SIZE` for MUL_MAT_ID on `cc == GGML_CUDA_CC_PASCAL`, the
  same as 08 on sm_60. 08 also lifted the cap for sm_61 and older, which its measurement did not cover.

Checked and unchanged: 36's `launch_fattn` call (the fattn files did not change upstream except one
dead `break`); the gist's grep rule (`ggml_backend_meta_buffer_simple_tensor(` = definition + the
ensure call) still holds after #30453 / #30217 / #26610; 31 and 37 merged clean next to upstream's
checkpoint work (#26004 checkpoints in the slot save file, #30498, #30567, #30574 draft state in the
slot file), and a slot save/restore round trip on the production line restores the checkpoints and
the draft state with identical follow-ups. 13 and #29797 (greedy sampler at temperature 0): the
greedy check is byte-identical to stock.

Upstream changes without a conflict that matter here:

- #30087 (GDN four columns per warp) changes the decode reduction order: greedy output on long prompts
  now differs from `p100-b11436` at a near-tied position (Q4_K_M, 22k-token prompt, ~75 tokens in), and
  stock b11682 differs from stock 6753a033f the same way. The perplexity references moved with the base:
  Q4_K_M F16 6.0806 -> 6.0638, Q6_K q8_0 6.0922 -> 6.1016 (20 chunks, branch = stock in both).
- #30449 caps a pinned host buffer at 4 GB; #30327 reads the CUDA env vars once
  (`ggml_cuda_fusion_disabled()`); upstream tags semver releases (v0.6.0, v0.7.0) next to b-tags.
- `-ctkd/-ctvd q8_0` (MTP draft KV in q8_0) is not usable with option A of the plan: at `-c 145000` the
  server loads with +482 MiB per card (the draft context reserves its own full-context F16 conversion
  buffer for the TILE path) and aborts on the first request.

New local patch 46 wins back most of the decode loss from #28175 and #30087 (section 46).
Validation on krk-lab is in the change log (2026-10-16 and 2026-11-09).

## Rebase onto 6753a033f (b11436)

2026-10-06: `p100-b10758` rebased onto `6753a033f` as `p100-b11436` (680 upstream commits, b10759 to
b11436 + 3). 53 commits applied unchanged (`git range-diff`), five more only moved context.
Resolved by hand:

- 13 (`common/sampling.cpp`): #27694 (probabilistic draft sampling for MTP) added an `rng` member at
  the same place; both kept, `rng` first. The prefilter stays exact under the new rejection
  sampling: `cur_p` holds the same post-chain top-k set, and a grammar reject still rebuilds the
  whole vocabulary. 43 then applied clean.
- 17, 19, 40, 42 (`norm.cu`, `norm.cuh`): #29393 fuses RMS_NORM + SCALE with a `do_scale` template
  flag and a `scale_out` parameter in the same slots the patches use. Now
  `rms_norm_f32<block_size, do_multiply, do_add, do_scale, do_pre_add, max_cache = 6>` with parameters
  `..., scale_out, pre_a, pre_b, pre_dst` and `rms_norm_f32_launch_1024<do_multiply, do_add, do_scale,
  do_pre_add>`; the new do_scale store uses the cached `xi`. Both fusion rules are kept (19 matches on
  ADD, #29393 on RMS_NORM).
- Gist (`ggml-backend-meta.cpp`): #23671 renamed the allocator to
  `ggml_backend_meta_buffer_type_alloc_buffer_n`; the gist side is kept (only `stc_static`). #29266 and
  #29793 merged clean. Upstream still has the buffer-global rotating containers: the gist is still
  needed. The grep rule at the end of the gist section still holds.
- 36 (`fattn-tile.cuh`, `fattn-common.cuh`): the six per-size launches of
  `launch_fattn_tile_switch_ncols1` take the patch's `launch_fattn_tile_cfg`; the FATTN_LOG block sits
  before upstream's re-indented launch. #27970 added `bool use_sparse` before `warp_size` in
  `launch_fattn`; the patch's own call merged clean but bound `warp_size` to `use_sparse` (it compiles
  and then fails at the first launch). It now passes `..., false, false, warp_size)`. Check that call
  after every rebase. 38 applied on top.
- 39 (`convert.cu`): #29155 vectorizes the same contiguous convert. Upstream's kernel measured equal
  on the P100, so the convert half of 39 is dropped (section 39); the dequant half stays.
- 37 (`server-context.cpp`) applied clean and gained one call, see section 37 (#28302).
- New local patch 45 fixes a scratch-pool bug in the gist that the newer `test-llama-archs` exposes.

Upstream changes without a conflict that matter here:

- #28068: the qwen35 GDN q/k norm is now `rms_norm(x, eps/n) * 1/sqrt(n)` (eps inside the root, as
  in flash-linear-attention) instead of `ggml_l2_norm`. qwen35 numbers differ from b10758, so compare
  only against stock built on the same base. Patch 18's L2_NORM sibling fusion and the l2_norm
  register cache never fire on qwen35 any more; #29393 fuses each norm with its scale instead, so
  every GDN layer has 2 q/k norm launches where it had 1: 1752 launches per token per card against
  1704, the likely cause of the -0.4% tg against `p100-b10758` (deferred code item: fuse the pair).
- #29856 gathers all recurrent states with one GET_ROWS. 24, 25 and 27 still fire at `--parallel 1`
  with the same per-token kernel counts as on b10758 (`GGML_CUDA_FUSE_LOG=1`).
- #28302: checkpoint min-step eviction only when the list is full (section 37).
- #28174: `preserve_reasoning` is on by default (earlier turns' reasoning stays in the prompt);
  `--no-reasoning-preserve` restores the old behaviour.
- #28334: `--mmap`, `--no-mmap`, `--mlock`, `-dio` removed in favour of `-lm/--load-mode`.
- Worth having: #29793 (inactive AllReduce shards cleared with FILL, not SCALE 0, so a NaN cannot leak
  into a `-sm tensor` result), #29638 (no draft tokens accepted after EOG), #27694
  (`--spec-draft-sampling probabilistic`), router fixes #29217 and #28539, #27530 (state cleanup
  after a failed restore).
- CMake: `GGML_CUDA_FA_ALL_QUANTS` is deprecated for `GGML_CUDA_FA_QUANTS`,
  `GGML_CUDA_PEER_MAX_BATCH_SIZE` is gone and `GGML_CUDA_CUB_3DOT2` became `GGML_CUDA_CCCL_VERSION`
  (empty = the toolkit's CCCL). The build line here uses none of them.

Validation on krk-lab is in the change log (2026-10-06).

## Local patches (p100x)

Written against this branch from measurements on the 2x P100 server (2026-09-03, see
`P100-OPTIMIZATION-PLAN.md` for the plan and `~/p100-opt/P100-OPTIMIZATION-LOG.md` on the server
for the numbers). Same rules as the upstream set: one commit each, a kill switch each.

| # | Patch | Scope | Fires for our models |
|---:|---|---|---|
| 31 | server-ckpt-adopt | host (server) | yes (hybrid/recurrent models, every follow-up request) |
| 32 | mmvq-q4k-hfma2 | sm_60 (CUDA) | yes (every Q4_K matvec at decode widths 1-8) |
| 33 | mmvq-k-hfma2 | sm_60 (CUDA) | yes (Q5_K and Q6_K matvec at widths 1-8, IQ4_XS at 4-8) |
| 34 | mmvq-k-shortk | sm_60 (CUDA) | yes (prefetch mode of the same kernels per type/width and k) |
| 35 | mmvq-cols-sm60 | sm_60 (CUDA) | yes (every quantized MUL_MAT of 9-64 columns: follow-up re-decodes, speculative verify above 8) |
| 36 | fattn-tile-p100 | sm_60 (CUDA) | yes (every flash-attention launch of the model: retuned tg entry for D=256; GQA 6 packing at 1-2 Q columns above n_kv 16384) |
| 37 | server-ckpt-save | host (server) | yes (hybrid/recurrent models, every context checkpoint save on a follow-up) |
| 38 | fattn-pb-tiebreak | sm_60 (CUDA) | yes (every one-Q-column flash-attention launch; GQA 6 packing now from n_kv 2560) |
| 39 | convert-vec | CUDA (all archs, measured on sm_60) | yes (every Q4_K / IQ4_XS dequant before a cuBLAS matmul: pp at every ubatch; the convert half was dropped on b11436) |
| 40 | norm-cache-5120 | CUDA | scalar path only since b12212: every scalar `rms_norm` of a 4097-5120 wide row, which since 19b leaves none on Qwen3.8-27B (all 129 per-token norms take the float4 path) |
| 41 | mmvq-k-f16-range | sm_60 (CUDA) | yes (every Q6_K matvec at widths 1-8 and IQ4_XS at 4-8; bug fix for 32/33, found on Gemma 4 31B) |
| 42 | norm-cache-5376 | CUDA | scalar path only since b12212: every scalar `rms_norm` of a 5121-6144 wide row (Gemma 4 31B's n_embd 5376, whose norms and, since 19b, pre-add take the float4 path) |
| 43 | sampler-prefilter-grammar | host (sampling) | yes (every request that carries `tools` with `tool_choice` auto, the coding-harness shape, where patch 13 was off; the MTP verify step doubles the gain) |
| 44 | cublas-src0-chunk | CUDA (all archs, measured on sm_60) | only above 256 MiB of converted src0, which on these models is exactly the LM head: `ngram-mod` verify batches (default 48-64), never for MTP in a configuration that runs (it would need `--spec-draft-n-max 32`, and J5 measured that widths above 10 do not survive a decode at `-c 160000`), every all-logits pass, and Gemma 4 31B, whose tied LM head is not row-split |
| 45 | meta-scratch-free-gen | host (meta backend, `-sm tensor`) | yes (bug fix for the gist: every graph-external set/get/memset of a tensor after a meta buffer was freed) |
| 46 | norm-gdn-decode | CUDA (norm: all archs; GDN: pre-Volta) | yes (every scalar 1024-thread `rms_norm` launch of every model, i.e. 19's pre-add norms until 19b, and since 19b the float4 1024-thread pre-add; the qwen35 GDN kernel at decode: 1-8 tokens per sequence up to b12212 (tg and MTP verify), on b12949 1-2 tokens without a replay, i.e. tg but not MTP) |
| 47 | state-prefault | host (common, server) | yes (hybrid/recurrent models: every context checkpoint created into a fresh buffer, i.e. every follow-up until the checkpoint list is full; every prompt-cache save). Measurable only without MTP: -15% per follow-up there, -0.5% on the MTP production line |
| 48 | state-thp | host (common; Linux) | yes (every state buffer of 32 MiB or more: hybrid/recurrent checkpoints and prompt-cache entries; huge pages only while the kernel has free 2 MiB blocks, i.e. on the production line with `--load-mode dio`). Fresh checkpoint 105 -> 53 ms with MTP |
| 49 | meta-scratch-data-only | host (meta backend, `-sm tensor`) | yes (bug fix for the gist: every graph-external memset/set/get of a compute tensor; it was a crash on Qwen4-35B-A3B with MTP, whose graph is larger than the free part of the pool) |
| 50 | mmvf-pascal-knob | sm_60 (CUDA) | a kill switch only (`GGML_CUDA_MMVF_PASCAL_LEGACY=1` turns patch 05 off); the fifth switch of the stock-math set |
| 51 | qwen4-mtp-hnorm | llama (arch `qwen4exp`, MTP head; every backend) | yes (Qwen4-35B-A3B with MTP: every draft step). Undoes upstream #33778 in the draft head: acceptance +0.013 to +0.019, decode +1.9 to +2.5%, same output text |
| 52 | dflash-sm-tensor-head | llama (meta split of `output.weight`) + common | only with a DFlash-family draft under `-sm tensor` (Muse Glimmer 1.5 since 2026-12-28): the target head is mirrored instead of split by vocab, else the draft aborts at load. Off for every other model |

### 31 server-ckpt-adopt

`tools/server/server-context.cpp`. For recurrent and hybrid models the server keeps context
checkpoints (copies of the recurrent state, 149.6 MiB for Qwen3.8-27B) so a later request can
roll back. Upstream (PR 20288) breaks the prompt batch at the start of the last user message and
at 4 and 4+n_ubatch tokens before the end, creating a checkpoint at each break regardless of
`--checkpoint-min-step`, and re-creates a checkpoint at the restore point after every restore.
On a 25k-token chat every 32-token follow-up therefore paid 1 restore, 3 erases, 3 x 150 MiB
checkpoint saves and 3 separate small decodes: 1302 ms prompt phase, 1.98 s wall.

The patch (a) makes `create_checkpoint` adopt the newest checkpoint when it already holds the
state at the batch start (the one just restored), instead of erasing and copying it again, and
(b) drops the forced break and the min-step bypass at the last user message; the periodic
user-message breaks and the two near-end breaks stay. Measured: prompt phase 1302 -> 732 ms,
follow-up wall 1.98 -> 1.41 s; regenerate and exact-repeat cases unchanged; editing the last
user message re-decodes 4 + the previous rendered reply extra (~10 tokens here). Not a math
change, but a follow-up is now decoded as one batch of 28 instead of 10 + 18, so greedy tokens on
follow-ups can differ from a legacy run at near-tied positions (batch-shape numerics of the
cuBLAS path). `LLAMA_SERVER_CKPT_LEGACY=1` restores upstream placement exactly.

b12212: checkpoints are `shared_ptr<const ...>` shared with the prompt cache (#30137). The adoption
casts away const and updates `id_task` only (rebase section).

### 32 mmvq-q4k-hfma2

`ggml/src/ggml-cuda/mmvq-q4k-f16-sm60.cu/.cuh`, a hook in `ggml_cuda_mul_mat_vec_q` next to the
patch 12 hook, and an activation cache in `common.cuh`. GP100 has no DP4A: patch 01 emulates
the int8 dot product with 4 `vmad` per 4 MACs, while `__hfma2` does 2 MACs per instruction at
full rate. Tier 0 showed tg is matvec-bound (`mul_mat_vec_q` 77% of a token at 315 GB/s of a
603 GB/s ceiling), so a Q4_K matvec on HFMA2 is the lever; patch 12 does the same for Q4_1,
which no K-quant model uses. Patch 33 renamed these files to `mmvq-k-f16-sm60.cu/.cuh` and
generalized them to Q5_K, IQ4_XS and Q6_K; the Q4_K path is unchanged.

The kernel expands the nibbles to half2 with LOP3 magic constants, accumulates one half2 per
sub-block, applies the 6-bit scales and mins in half and sums the blocks in FP32. The
activations are converted once per matvec to half scaled by the amax of each 256-element
block (plus per-sub-block sums for the min term), stored so that a warp step reads one
contiguous 512 B line per slot, and the next step's header and nibbles are prefetched into
registers at widths 1 and 2 (the register budget does not allow it above). Widths 1-8 in one
template, 2 rows per block at width 1 and 4 above; the same single-slot activation cache as
the q8_1 path, so gate and up share one conversion.

Measured on 4096x14336 (us per call, new vs the int8 path, same binary): width 1 70 vs 104
(1.49x, 471 GB/s of weights), 2 96 vs 167, 3 105 vs 232, 4 127 vs 296, 5 136 vs 389, 8 224
vs 632. Model tg on Qwen3.8-27B-UD-Q4_K_M: +2.5% (30.0 vs 29.3 t/s at d0, 28.9 vs 28.3 at
d16384). That file is a mixed quant in which Q4_K is only 17.7% of the tg kernel time (Q5_K
24.7%, IQ4_XS 19.4%, Q6_K 9.0%, Q3_K 3.5%), and the model's k=5120 shapes reach 373 GB/s
against 459 at k=14336, so the kernel is 1.21x in-model. The same treatment for Q5_K, IQ4_XS
and Q6_K is the follow-up that carries the tg gain.

Math change (half accumulation within a block). Perplexity (wiki.test.raw, `-c 2048 -b 2048`,
decoded at `-ub 1` over 4 chunks and `-ub 8` over 10 chunks so that the matvec path is what runs;
the plan's `-ub 2048` run never touches it): ub 1 new 6.2352 vs int8 path 6.2431 (-0.13%), ub 8 new 5.4006 vs 5.3942 (+0.12%); the int8
path equals the stock build to the last digit in both. Greedy (`--temp 0 --seed 1`, 256 tokens):
the int8 path is byte-identical to stock; the new path matches for the first 76 words and then
takes a different continuation at a near-tied token.
Kill switch `GGML_CUDA_DISABLE_MMVQ_F16_K=1` (restores the int8 path exactly); tuning knobs
`GGML_A16K_ROWS`, `GGML_A16K_NWARPS`, `GGML_A16K_PF`, `GGML_A16K_SMALL_GRID`,
`GGML_A16K_NCOLS_MIN`, `GGML_A16K_NCOLS_MAX`, `GGML_A16K_LOG=1`.

b11682: the cache members in `common.cuh` sit in front of upstream's new `= {}` initializers (#30420).

### 33 mmvq-k-hfma2

`ggml/src/ggml-cuda/mmvq-k-f16-sm60.cu/.cuh` (patch 32's `mmvq-q4k-f16-sm60.cu/.cuh` renamed and
generalized), the hook in `ggml_cuda_mul_mat_vec_q` and the `a16k` activation cache in `common.cuh`
(its key gains an activation layout id). Extends the HFMA2 matvec of patch 32 to the other quant
types of the UD-Q4_K_M: Q5_K (24.7% of its tg kernel time), IQ4_XS (19.4%) and Q6_K (9.0%, mostly
`output.weight`, the 1 GB LM head at k=5120). Kernel, launcher and quantizer take a `ggml_type`
template parameter with a small per-type traits struct; the Q4_K arm keeps patch 32's exact
instruction sequence and its numbers to 0.1 us.

Per type. Q5_K has the Q4_K header and qs order plus a 32 B high-bit plane: every lane loads the
plane (the L1 serves 3 of the 4 lanes of a block), one funnel-shift rotate per pair puts the bit at
mantissa bit 4 (low nibble) or 8 (high nibble) and the existing LOP3 folds it in, 8 instructions more
per 8 weights (24% of the width-1 kernel time). IQ4_XS blocks are 8 B aligned (136 B), so header and
qs are LDG.64; each 16 B run of qs is one 32-element sub-block (low nibbles 0-15, high 16-31), so the
quantizer has a second activation layout and the two accumulators split the words 4+4; the values
come from `kvalues_iq4nl`, held biased by 128 in 4 registers and resolved with the `__byte_perm`
trick of `get_int_from_table_16`, then one more `__byte_perm` inserts the 0x64 high byte (16
instructions per 8 weights against 5 for Q4_K). Q6_K blocks are 2 B aligned (210 B), so every
32-bit word is two aligned loads and a funnel shift by a per-row constant (20 load instructions per
block against 3 for Q4_K); lane g takes the format's natural group (`ql[l]`, `ql[l+32]`, `qh[l]` of
half g>>1, l in the 16-run g&1), so the four lanes read ql and qh once between them, holds 4
sub-block accumulators and applies the int8 scales in half; the -32 sits in the magic constant.

Per-type defaults from a rows x prefetch sweep at every width: prefetch to width 2 for Q4_K/Q5_K
and to width 4 for IQ4_XS/Q6_K; rows 2 at width 1 and 4 above, except Q5_K at width 8, IQ4_XS at
widths 2-3 and Q6_K at widths 4 and 8 (2 rows). Two warps per block win 6-7% for Q6_K at widths 1-3
on the 56-block test shape but lose 0.4% tg in the model (k=5120 leaves 20 blocks to split), so the
grid rule of patch 32 stays. IQ4_XS runs the new path only from width 4 up: its int8 matvec already
reaches 399 GB/s at width 1 on GP100 (78 us on 4096x14336, 70% of the measured DRAM ceiling,
against 317 GB/s for int8 Q4_K), the best HFMA2 config is 6% slower there and enabling it costs
4.8% tg in the model. Beating it needs a different kernel structure, not a better table.

Measured (test-backend-ops perf, 4096x14336, us per call, new vs the same binary with that type on
the int8 path): Q5_K width 1 96.9 vs 131.4 (1.36x, 417 GB/s of weights), 2 121.4 vs 199.4, 3 144.4
vs 264.7, 4 148.3 vs 318.8, 5 166.4 vs 412.1, 8 291.9 vs 659.7 (up to 2.48x); Q6_K width 1 147.5 vs
206.3 (1.40x, 327 GB/s), 2 164.2 vs 221.6, 3 180.8 vs 248.9, 4 215.1 vs 290.9, 5 200.6 vs 365.7, 8
342.3 vs 499.1 (up to 1.82x); IQ4_XS width 4 148.1 vs 162.4, 5 158.0 vs 259.0, 8 228.6 vs 434.5
(1.10x-1.90x). Model tg on Qwen3.8-27B-UD-Q4_K_M (`-sm tensor -fa on`, tg64, two alternating passes):
31.57 t/s at d0 and 30.28 at d16384, against 30.02 / 28.77 with patch 32 alone and 29.30 / 28.23 on
the int8 path: +5.2% over patch 32 at both depths, +7.8% / +7.3% over the int8 path. Per type at d0:
Q5_K +3.0%, Q6_K +2.1%, IQ4_XS 0 at width 1 by design. nsys over 64 tokens: the Q5_K matvec 1061 ->
931 ms (1.14x in-model, the k=5120/6144 shapes again), Q6_K 385 -> 295 ms (1.30x), total tg kernel
time 4308 ms before patch 32 -> 3983 ms (-7.5%); IQ4_XS is now the largest kernel (841 ms, 21.1%).

Math change as in 32. Perplexity (wiki.test.raw, `-c 2048 -b 2048`, `-ub 1` over 4 chunks and
`-ub 8` over 10): new 6.2364 / 5.4074, int8 path 6.2431 / 5.3942 = stock to the last digit, i.e.
-0.11% / +0.25%. Greedy (256 tokens): the kill-switch path is byte-identical to stock; the new path
diverges after the same 76 words as patch 32's Q4_K-only path. Full `test-backend-ops` 14675/14675
on CUDA0 and on CUDA1. No spills in the default configs (Q6_K width 7 with 4 rows spills 48 B and is
not in the perf set; the width 6-7 defaults are interpolated).

Kill switches `GGML_CUDA_DISABLE_MMVQ_F16_K=1` (all types, exact int8 path) and
`GGML_CUDA_DISABLE_MMVQ_F16_K_TYPES=q5_K,iq4_xs,q6_K,q4_K` (comma separated `ggml_type_name`
values, per type). Knobs as in 32; `GGML_A16K_NCOLS_MIN` now overrides the per-type minimum
(`GGML_A16K_NCOLS_MIN=1` forces IQ4_XS on at width 1), `GGML_A16K_LOG=1` prints the type.
Left for later: a layer with an IQ4_XS gate and a Q5_K up converts its activations twice at widths
4-8 (different layouts; a two-slot cache would fix it, ceiling ~1.7% of kernel time), and the
short-k gap (plan item B4c) now costs all three types.

### 34 mmvq-k-shortk

`ggml/src/ggml-cuda/mmvq-k-f16-sm60.cu` only (+141/-60). Plan item B4c: the HFMA2 K-quant matvec
ran the model's k=5120 and 6144 tensors (20 and 24 blocks) at 0.74-0.81 of its k=14336 rate.
Measured first with a new timing tool that runs the in-tree kernel at any (type, k, rows, width)
(`~/p100-opt/b4c/shape.cpp` on the server; `test-backend-ops perf` only has m=4096 k=14336): the
gap is a width-1 effect (at widths 4 and 8 the short shapes are as fast as the long ones), it is the
k loop and not the grid (a 69632-row grid at k=5120 still saturates 24% below k=14336), and a warp
pays a fixed 0.38 of an 8-block step while the streaming part already runs at 566 GB/s, within 3% of
the DRAM ceiling. So only the fixed part is addressable, and the existing knobs (rows, nwarps,
prefetch swept at k=5120/6144) gave at most 3% and never the same setting for two shapes of one type.

The change is a third prefetch mode. The header of a step (the 6-bit scales and mins, or Q6_K's
int8 scales and d) is only read after the step's accumulation loop, so it can be loaded at the top
of its own step instead of riding in the prefetch buffer (pf mode 2: 4 registers per row less than
mode 1, at the price of a load latency covered only by the step's own 8 words). Which side wins is
decided per type and width by a bitmask (`a16k_pf2_widths`: Q4_K widths 2 and 4, Q5_K 1 and 2,
Q6_K 2 and 3, IQ4_XS 3 and 4) and at width 1 by the k range (`nblocks < 24`, i.e. the k=5120
tensors; at k=14336 mode 1 wins by 5-7%). Rows and nwarps are unchanged. Width 1 stays on mode 1
for Q4_K (a wash: +3.7% at 8704 rows, -2.2% at 5120, +0.1% in the model) and Q6_K (+1% on the short
shapes, -1.3% on the LM head, which is 77% of the type's bytes). One trap worth recording:
`-sm tensor` halves the rows each GPU sees, so a rule tuned on full-row shapes can flip sign in the
model; the width-1 rule was re-measured at per-GPU row counts (`b4c/split.sh`) before it was
narrowed to Q5_K.

Measured (us per call, new vs `GGML_A16K_SHORTK=0`): at m=4096 k=14336 Q4_K width 2 88.2 vs 95.9
(+8.1%) and width 4 121.0 vs 127.0 (+4.7%), IQ4_XS width 4 142.2 vs 148.3 (+4.1%), Q6_K width 2
160.7 vs 164.2 and width 3 178.0 vs 180.7, everything else within noise; at the model's k=5120
shapes Q5_K width 1 +2.2-4.9%, Q4_K width 2 +6-8%. Model tg 31.72 vs 31.57 t/s at d0 (+0.5%) and
30.46 vs 30.30 at d16384 (+0.5%), +8.2% / +7.7% cumulative over the int8 path; speculative verify
widths (`-p 2,4,8 -n 0`) +4.0% at 2 (noisy), +2.1% at 4, unchanged at 8. nsys: Q5_K matvec 928 ->
898 ms (-3.3%), Q4_K and Q6_K unchanged by design, total tg kernel time -0.5%; the LM head is
untouched at 1.43 ms per call.

No math change: greedy output is byte-identical to `GGML_A16K_SHORTK=0`, perplexity equals patch
33's to the last digit (6.2364 / 5.4074), the kill-switch path stays byte-identical to stock. Full
`test-backend-ops` 14675/14675 on CUDA0 and CUDA1. No spills in the new instantiations.

Kill switch `GGML_A16K_SHORTK=0` (restores the patch 33 configuration exactly); knobs
`GGML_A16K_SHORTK_NB` (block count below which width 1 takes mode 2, default 24) and `GGML_A16K_PF`
now accepts 2; `GGML_A16K_LOG=1` prints `pf=`. Not done, with numbers: a half-step pipeline (4 blocks
per warp step) lost 18-26% because halving the bytes in flight per warp costs more than the shorter
pipeline drain saves, which is also the argument against the plan's 4-blocks-per-step candidate;
`__launch_bounds__` min-blocks lost 1-7% and made Q5_K spill; the short-k gap itself stands at
0.74-0.81 of the long-k rate for everything except Q5_K.

### 35 mmvq-cols-sm60

`ggml/src/ggml-cuda/mmvq.cu`, `mmvq.cuh` and `mmvq-k-f16-sm60.cu` (+142/-15). Plan item A8,
dispatch only: no kernel is changed. GP100 has no DP4A, so `ggml_cuda_should_use_mmq` refuses
every dense quantized `MUL_MAT` and everything wider than `MMVQ_MAX_BATCH_SIZE` (8) is dequantized
to F16 and multiplied by cuBLAS. Measured first at the model's per-GPU shapes with a copy of the
B4c shape tool (`~/p100-opt/a8/`): the step at 9 columns is 8.0x (Q4_K 5120x8704: 176 us at width 8,
1409 us at width 9, for 12.5% more work), and from there cuBLAS is nearly flat to 64 columns,
because what it spends is the dequantization of the whole weight matrix plus the F16 round trip and
not the GEMM. The matvec costs 8-64 us per column depending on type and shape, so a loop of column
chunks stays cheaper until the chunk count catches up; the crossover is 105-133 columns for Q4_K,
89-113 for Q5_K, 94-120 for IQ4_XS, 60-104 for Q6_K and 43-51 for the int8 path (Q3_K).

The change is a loop over column chunks in the two matvec host entries plus one branch in the gate.
`ggml_cuda_should_use_mmvq` gets an sm_60 arm (`cc == GGML_CUDA_CC_PASCAL`, 600 exactly, so sm_61
with its DP4A and MMQ is untouched) returning `ne11 <= ggml_cuda_mmvq_max_cols_sm60(type)`, a
per-type ceiling. `ggml_cuda_mul_mat_vec_q` quantizes the activations once for all `ne11` columns
as before and then calls `mul_mat_vec_q_switch_type` once per chunk with the src1 and dst column
offsets; `ggml_cuda_mmvq_k_f16_sm60` does the same around its width `switch`, offsetting the three
parts of the a16k activation cache. `MMVQ_MAX_BATCH_SIZE` itself, `get_mmvq_mmid_max_batch`, the
`ids` asserts and every other architecture are unchanged, and `mul_mat_id` never enters the loop.

The split is `ceil(ncols/7)` nearly equal chunks, not 8 columns until the remainder: the kernel's
cost per column has its minimum at width 5-7 because the width-8 configuration needs the most
registers per row, and 28 columns as 7+7+7+7 cost 552 us against 624 us as 8+8+8+4 (Q4_K
5120x8704). It has a floor, though: when that split would put a chunk below 6 columns the fewest
chunks are taken instead, because a narrow chunk costs more in the model than the per-call time of
the kernels suggests (16 columns as 8+8 spend 8% less matvec kernel time in nsys than as 6+5+5,
and 8% more pp; the per-call table has 6+5+5 0.3% ahead; the mechanism is not explained). The
floor moves only n = 15, 16, 22, 23 and 29.

Ceilings (measured, per type): Q4_K 64, Q5_K 48, Q6_K 32, IQ4_XS 64, everything else 32. Each is
the largest width at which the loop still won on every per-GPU shape of the model, cross-checked
with `llama-bench`, which is slightly more favourable to the loop than the per-call table (Q3_K at
32 is a wash per call but 5% faster than cuBLAS in the model, so 32 and not 28).

Measured (`llama-bench -m $MODEL_Q4 -ngl 99 -sm tensor -fa on -b 2048 -ub 2048 -p <w> -n 0 -r 5`,
pp t/s, new against `GGML_CUDA_MMVQ_MAX_COLS_SM60=8`):

    width      9    12    15    16    22    23    24    28    29    32    48    64    96   128
    old    23.5  30.7  37.2  39.6  44.2  46.1  48.0  55.9  57.3  62.8  90.5 117.2 130.9 217.0
    new    90.7 110.2 107.2 112.6 116.3 114.6 119.8 128.3 121.6 121.3 129.2 131.6 130.9 218.8
    x      3.87  3.59  2.88  2.84  2.63  2.49  2.50  2.30  2.12  1.93  1.43  1.12  1.00  1.01

tg and pp2048 do not move (tg64 31.54-31.72 t/s in both arms, pp2048 420.5-421.3 in both, pp8
unchanged). Per call the loop is 3.1-7.6x at 9 columns, 2.0-3.4x at 28 and 0.7-1.5x at 64
depending on the type, Q4_K best and the int8 path worst. nsys at pp28: total GPU kernel time
3999 -> 1768 ms, the 2457 ms of `maxwell_hgemm_128x64_tn` and the 1268 ms of `dequantize_block_*`
replaced by 1329 ms of `mul_mat_vec_k_a16` and 198 ms of `mul_mat_vec_q`. End to end (the J4
harness, a 23570-token chat and 10 follow-ups, each a 32-token re-decode): prompt phase 709.7 ->
434.3 ms (1.63x), whole request 1.344 -> 1.074 s (-20%), the 16 generated tokens unchanged at 528
vs 531 ms, the first 23570-token request unchanged at 66.3 vs 66.0 s. At these widths the Q6_K
LM head no longer allocates its 1.27 GB F16 copy per call (the small-batch half of plan item A4).

The result differs numerically from cuBLAS F16 at widths 9 to the ceiling (F16 or int8 activations
instead of an F16 GEMM with F32 accumulation), the same trade patches 32-34 make at widths 1-8.
Perplexity (wiki.test.raw, `-c 2048 --chunks 10`): -ub 16 5.4074 against stock 5.4076 (-0.004%),
-ub 32 5.4069 against 5.4267 (-0.36%), -ub 64 5.4292 against 5.4247 (+0.083%); the kill switch at
-ub 32 gives 5.4267, stock to four decimals. 256 greedy tokens are byte-identical between new and
old at -ub 512 and at -ub 16, so A8 does not move the sampled tokens on that prompt at all; the
branch's divergence from stock at word 76 is patch 32/33 and disappears with
`GGML_CUDA_DISABLE_MMVQ_F16_K=1` on top of the kill switch. Full `test-backend-ops` 14675/14675 on
CUDA0 and CUDA1.

Server prompts (SW3S, 2026-12-04): for a hybrid model `llama-server` decodes every prompt as `[0, n-4)` plus
`[n-4, n)`, so that it can save a context checkpoint before the last 4 tokens (upstream's `checkpoint_offsets
{4 + n_ubatch, 4}` in `server-context.cpp`). The MTP draft context decodes the same batch. So a prompt of 13
tokens up to the ceiling + 4 puts its first batch on this path. The 4-request MTP smoke's first batches are 27, 22,
21 and 26 columns. With the other three stock-math switches, requests 1 and 2 differed from stock: a near tie at
character 872 of request 1, and other draft acceptance in request 2. Adding `GGML_CUDA_MMVQ_MAX_COLS_SM60=8` made
all 4 requests equal stock. The flip sits exactly at the batch width: for request 1's 22 columns, ceiling 21 gives
stock's text and ceiling 22 the branch's. `llama-completion` on request 1's 26-token prompt diverges the same way.
The stock-math set is four switches since then (test checklist).

Kill switch `GGML_CUDA_MMVQ_MAX_COLS_SM60=8` (or `=0`): every type goes back to 8, the a16k width
gate is the pre-A8 one and both loops run exactly once with no offset, i.e. the launches of
27d6d7876. Values below 8 are clamped to 8. Knobs: `GGML_CUDA_MMVQ_COLS_CHUNK=N` (2-8, default 7)
sets the target chunk width and with it the floor (N-1), so 8 means "fewest chunks";
`GGML_CUDA_MMVQ_COLS_LOG=1` prints the first 32 chunked calls. Not done, with numbers: a per-type
chunk width (Q6_K and Q3_K want 8, the others 7, worth 3-17% on their share of the bytes, left as
one global rule); a ceiling above the values above, which loses at 96 and 128 columns (a uniform
1024 costs 38% of pp128); and Q4_1, whose dedicated HFMA2 kernel still stops at 8 columns, so its
wider batches take the int8 chunk loop.

### 36 fattn-tile-p100

`ggml/src/ggml-cuda/fattn-tile.cuh`, `fattn-common.cuh` and `fattn.cu` (+251/-42). Plan item C2,
with C3 and C4 folded in as measurements. The Pascal FP16 flash-attention tile table has carried a
"TODO optimize kernel parameters for FP16 NVIDIA (P100)" since it was written, and only GP100 uses
it: sm_61 takes the FP32 table (slow FP16), Volta and newer take the MMA kernel. Two things were
wrong for Qwen3.8-27B, which is D=256 with 24 q heads and 4 kv heads (GQA 6; 12 and 2 per GPU
under `-sm tensor`), not the D=128 the plan assumed. Every FLASH_ATTN_EXT of the model picks the
tile kernel (`GGML_CUDA_FATTN_LOG=1` log of every launch in `~/p100-opt/log/C2-41.log`).

First, `occupancy` in that table is only the `__launch_bounds__` min-blocks hint, i.e. the register
budget `65536/(nthreads*occupancy)`. At the tg entry (`ncols 2`, 64 threads, occupancy 2) that
budget is 512 registers per thread, above the hardware maximum of 255, so ptxas is unconstrained
and spends all 255, and exactly 4 blocks of 2 warps fit per SM: 8 of the SM's 64 warp slots. The
entry is not "occupancy 2", it is "no register limit", the least occupied entry of the table.
`(128, 4, 64, 64)` gives ptxas a real 128-register budget and two warps per KV tile: +1.7% at
n_kv 32768 and +9.6% at 131072 per launch, nothing lost at 4096. Sweeping the other parameters says
`nbatch_K` must stay 64 (every 32 loses 8-19% at depth: 64 contiguous bytes per K row per load
instead of 128, and eight KQ steps per tile instead of four) and that the `ncols 32` (prompt) entry
is already optimal: 14 candidates, none faster, the best 1% slower.

Second, and this is where the time is: with the power-of-two `ncols2` chain a GQA ratio of 6 lands
on `ncols2 = 2`, so three CUDA blocks per kv head each stream the whole K/V. Forcing `ncols2 = 1`
(six streams) costs 2.3x the time at every depth, i.e. the re-read is paid in DRAM time, so the
patch adds `ncols2 = 6`: a `(256, 256, 6)` table entry (192 threads = 6 warps, one Q column each,
occupancy 4, `nbatch_fa 64`, `nbatch_K 64`), a `(256, 256, 12)` entry for two Q columns, and a
branch before the `% 2` case that takes them. `nwarps` need not be a power of two (6 warps), but
`KQ_cs = min(cpw, 4)` must be, which rules out 2 and 4 warps for `ncols 6`. The branch is gated on
`K->ne[1] >= 16384 && K->ne[2] >= 2 && gqa_ratio % 8 != 0` and on at most 2 Q columns, all four
clauses measured: below n_kv 16384 the L2 already absorbs most of the re-read (the shipped path
runs at a nominal 855 GB/s there, above the 603 GB/s DRAM ceiling) while the coarser grid, one
output tile per kv head instead of three, costs 5-11%; with one kv head the grid is a single output
tile and it costs up to 50%; multiples of 8 pack more per block on `ncols2 = 8`; and
`cols_per_block 24` for 3-8 Q columns loses 14-17% at 4k for a 10% gain at 32k. The gate sat at 16384
in this patch because the curve was non-monotonic between 2k and 8k: the `parallel_blocks` search
ignores the ragged last KV tile (`ntiles_KV % parallel_blocks`), so at 8192 16 of 224 blocks do two KV
tiles and the wave waits for them. Patch 38 (item C2b) fixes that in `launch_fattn` and lowers the
gate to 2560.

Measured per launch (`~/p100-opt/c2/fa-shape.cpp`, one FLASH_ATTN_EXT op at the model's per-GPU
shape, new vs `GGML_CUDA_FATTN_TILE_LEGACY=1`): tg 1.12x at n_kv 16384, 1.31x at 32768, 1.46x at
65536, 1.70x at 131072 (485 us against 824, 553 GB/s of K/V read once, 92% of the card's read
ceiling); two Q columns 1.20x / 1.43x / 1.60x at 16384 / 32768 / 131072; everything else unchanged
to three digits. Model (`llama-bench -p 0 -n 64`, median of two alternating passes): tg 31.90 vs
31.70 t/s at d0 (+0.7%), 30.93 vs 30.47 at d16384 (+1.6%), 30.02 vs 29.06 at d32768 (+3.3%),
28.37 vs 26.31 at d65536 (+7.9%); pp2048 419 vs 419 t/s at d0 and 333 vs 335 at d16384
(unchanged); speculative verify widths 2, 4 and 8 unchanged. Server harness at a 23.6k context
(`tmp/j4run.sh` style): the generation part of a follow-up 517.7 vs 528.5 ms (+2.1% tg),
`prompt_ms` and the 23570-token first request unchanged. Prompt processing is untouched by design.
Extrapolated to the production `-c 160000` (about 30% attention share at 130-160k, kernel 1.70x):
about +12% tg, not measured.

Correctness: `test-backend-ops` 14675/14675 on CUDA0 and CUDA1 (and 2942/2942 of
`-o FLASH_ATTN_EXT` with and without the kill switch), but the suite has no small-batch GQA 6 case
(its only `hsk 256, nr23 {6,1}` cases are `nb = 512`, which take `ncols2 = 2` as before), so the
new path is covered by `~/p100-opt/c2/check6.sh`: 14 shapes (n_kv 256 to 65536, 1 to 4 kv heads,
GQA 4, 6 and 12, 1 and 2 Q columns) against the CPU backend, NMSE 1.2e-6 to 1.8e-4, within a few
percent of the legacy path's figure. Run it after every rebase that touches `fattn-tile.cuh`.
Perplexity (`-c 2048 --chunks 20` and `-c 32768 --chunks 4`) identical to stock to the last digit
in all arms, as expected: perplexity is prompt processing and never runs the changed paths.
Greedy 128 tokens after a 22054-token prompt (`-c 24576`, the `ncols2 = 6` kernel runs during
generation): new, old and stock byte-identical.

Kill switch `GGML_CUDA_FATTN_TILE_LEGACY=1` restores the b10758 kernels exactly (the changed
`ncols 2` entry is instantiated a second time with its old values behind a template `cfg` index,
and the `ncols2 = 6` branch is skipped); the legacy per-launch times reproduce the pre-patch
measurements to 0.1%. Knob `GGML_CUDA_FATTN_LOG=1` prints one line per distinct flash-attention
launch tuple (kernel kind, ncols1/ncols2, config, blocks per SM, parallel_blocks, grid); off by
default. Compile time of `fattn-tile-instance-dkq256-dv256.cu` 73.3 s against 65.5 s. The
`(256, 256, 6)` and `(256, 256, 12)` rows added to the FP32 and the two AMD tables exist so the
kernel compiles for those targets; they are never reached (the branch is GP100 only) and were not
measured.

Not done, with numbers: the `ncols 32` prompt entry (14 candidates, best 1% slower than shipped);
the `ncols 4/8/16` speculative-verify entries (every candidate that gains 5-16% at depth loses
1-13% at n_kv 4096, and they are unreachable for a GQA-6 model at 1-2 columns anyway);
`cols_per_block 24` for 3-8 Q columns (above); the vector kernel for single-column tg (plan item
C3: 1.4-1.8x slower than the tile kernel at every KV length, no threshold wins); forcing
`parallel_blocks` above what the search picks (plan item C4: 2x costs 6-21%, 4x up to 83%; the
search already fills exactly one wave, `ntiles_dst 6` x `pb 37` = 222 of 224 block slots).
Rebase note: all three files are upstream-churned; the table edits are one-line entries, the
launcher edit is the `launch_fattn_tile_cfg` indirection in every `cols_per_block` case of
`launch_fattn_tile_switch_ncols1`.

b11436 notes: #27970 added `bool use_sparse` to `launch_fattn` in front of `warp_size`; the tile
launch here passes `false` for it (a clean merge had bound `warp_size` to it, see the rebase section).
Output: on a 22k-token prompt the greedy continuation leaves stock after about 75 tokens with this
patch on and is byte-identical with `GGML_CUDA_FATTN_TILE_LEGACY=1` (fusion, the 38 tiebreak and the
GQA 6 packing switched off one at a time do not restore it), so the retuned tile changes the
summation order, not the result: perplexity 5.8752 for both at `-ub 2048`, `check6.sh` maxdiff and
NMSE equal to the b10758 run in all 44 rows. Short prompts are byte-identical.

### 37 server-ckpt-save

`tools/server/server-context.cpp` (+49/-2). Plan item J4b. `create_checkpoint` drops at least one old
checkpoint and then appends a new one on every follow-up request, and the new one allocated its own
storage: for Qwen3.8-27B that is a fresh 149.6 MiB `std::vector` per request, 72.8 ms to allocate and
first-touch (page-fault bound at 2.2 GB/s) plus 8.5 ms to give the old mapping back to the kernel,
against 30.4 ms for the device-to-host copy that fills it. The patch moves `data_tgt` (and `data_dft`
when a draft context exists) out of every checkpoint the two eviction loops drop into a local spare
and into the new checkpoint right after `emplace_back()`, so `update_tgt` resizes a vector that
already has exactly that size, neither an allocation nor a zero-fill, and the state copy overwrites
every byte. The `created context checkpoint` trace line now also reports how long the save took.

The item's premise in the plan ("150 MiB DtoH in 200 ms vs 37 ms restore") was wrong twice, measured
first with scratch timers on the real server path (`~/p100-opt/log/J4b-notes.md` section 1): the
768 shard copies of the recurrent state take 30.5 ms at 5.14 GB/s, faster than the 36.9 ms HtoD
restore; and `llama_state_seq_get_data_ext` calls `ctx->synchronize()` before it reads anything, so
the allocation that ran before it was hiding about 66 ms of decode still in flight from the preceding
28-token prompt batch. Removing the allocation exposes that wait, which is why the gain is 16 ms and
not 80.

Measured on a 23.5k-token chat, 32-token follow-ups (`~/p100-opt/j4b/chain1.sh`, `chain2.sh`, two
passes with the arms alternated): the create window (erase to "created") 112.4 -> 96.4 ms, prompt
phase 433.3 -> 416.9 ms (-3.8%), token generation unchanged (517.5 vs 518.1 ms per 16 tokens), client
wall 1.060 -> 1.057 s (inside the +-15 ms scatter of the end-to-end measurement), RSS 2.98 GB and
locked memory 0 in every arm. The kill switch reproduces the unpatched build exactly (433.3 / 112.4 ms
against 432.8 / 112.2 ms). Edit and regenerate requests (the harness cases c, c2, b1, b2, a2) do not
improve: their old checkpoint is dropped by the "erased invalidated context checkpoint" loop in
`update_slots`, outside `create_checkpoint`, so there is nothing to recycle; covering them needs a
spare that outlives one call, i.e. a permanent 149.6 MiB per slot, not taken for 16 ms.

Correctness: in a scratch build every checkpoint was saved a second time into a fresh buffer and
compared byte for byte, 17/17 identical with the patch on and 17/17 with the kill switch on;
`prompt_n` identical across arms in every case. `test-save-load-state -c 4096 -n 64` passes on both
builds; `llama-bench` tg64 31.90 vs 31.92 t/s and pp2048 420.87 vs 420.87 t/s (control: nothing below
the server is touched). `test-backend-ops` not needed. Kill switch `LLAMA_SERVER_CKPT_SAVE_LEGACY=1`
(read once in `load_model` next to patch 31's switch, logged as a warning) restores a fresh buffer per
checkpoint.

Not done: a pinned (`ggml_backend_dev_host_buffer_type`) checkpoint buffer, which the microbenchmark
(`~/p100-opt/j4b/copy-bench.cu`) prices at 30.4 -> 16.2 ms for the save and 35.1 -> 18.1 ms for the
restore, because it needs a pinned allocator for `common_prompt_checkpoint` (with copy semantics for
`server_prompt::clone()`), a fallback when the allocation fails, and up to `--ctx-checkpoints`
(default 32 on this branch) x 149.6 MiB of locked memory per slot. Batching the copies asynchronously
is worth nothing without it (pageable DtoH is synchronous in the driver: 27.7 vs 28.3 ms) and would
need a segmented path in `ggml_backend_meta_get_tensor_async`, which asserts `n_segments == 1`; the
real tensors split into 3 (ssm) and 5 (conv) pieces per layer on two GPUs.

b11436 notes: upstream #28302 ("apply checkpoint min-step eviction only when the checkpoint list is
full") runs the min-step loop only once the list holds `--ctx-checkpoints - 1` entries, and adds a loop
that erases an older checkpoint at the same `n_tokens` ("superseding"); that loop now recycles too.
Until the list is full nothing is dropped, so nothing is recycled and each follow-up allocates as
stock does; the patch pays from then on. Measured with the production flags (`-c 149000 --cache-ram
16384`, 36 follow-ups on a 23.6k chat): the list reached 31 at follow-up 28 (14 with both kill switches
and on stock, which create 3 checkpoints per follow-up against 1 with patch 31), process memory 1.3 ->
5.6 GB at about 155 MiB per checkpoint and then flat, follow-up prompt phase 425.7 ms against 704.0 ms
with `LLAMA_SERVER_CKPT_LEGACY=1 LLAMA_SERVER_CKPT_SAVE_LEGACY=1` and 1299.6 ms on stock upstream.
`--ctx-checkpoints` bounds that memory (32 x 149.6 MiB per slot at the default).

b12212: with #30137's shared checkpoints, a buffer is recycled only when the slot holds the last
reference (`use_count() == 1`); the shared case was reached with `--ctx-checkpoints 8` and two
conversations through the prompt cache ("recycle skipped ... use_count = 2"), and the cache entry's copy
restored intact later. Re-measured (j6 chain): fresh checkpoint 173-182 ms, recycled 93-99 ms, so 37 is
worth about 80 ms per creation once the list is full; patch 47 brings fresh creations back to ~105 ms.

### 38 fattn-pb-tiebreak

`ggml/src/ggml-cuda/fattn-common.cuh` and `fattn-tile.cuh` (+58/-13). Plan item C2b, the follow-up
patch 36 asked for. The `parallel_blocks` search in `launch_fattn` (the non-stream-k path, i.e.
everything on Pascal) maximises how full a wave of blocks is and never looks at
`ntiles_KV % parallel_blocks`. Block `y` walks the KV tiles `y, y+pb, y+2pb, ...`, so a block does
`ceil(ntiles_KV/pb)` tiles and its neighbours one less, and the launch ends when the longest block
does. At the model's tg shape the search lands on `pb = 112` (`ntiles_dst 2` x 112 = 224 = one full
wave of 56 SMs x 4 blocks) for every n_kv from 8192 up, so at n_kv 8192 exactly 16 of 112 blocks per
output tile do a second KV tile: one round of 224 blocks, then a round of 32. Timing the rounds
apart (launch overhead about 15 us) gives 28 us for the 224-block round and 18 us for the 32-block
one, and a 128-block round also costs 18 us: below about 128 blocks this kernel is pure latency and
a ragged tail throws away a whole round.

The patch adds, after the existing search and only when `ncols1 == 1` (one Q column per block) on
Pascal: `rounds = ceil(ntiles_KV/parallel_blocks)`, then
`parallel_blocks = max(pb_start, ceil(ntiles_KV/rounds))`. That is by construction the smallest
`parallel_blocks` with the same number of rounds, so it never adds a round, never adds a wave, only
lowers `parallel_blocks` (less combine work), and reduces to today's choice whenever the search's
value is already the smallest with that round count: a tie-break, not a re-optimisation. Two Q
columns are excluded because the measurement says the opposite there: that kernel does twice the
arithmetic per K/V byte, is not bandwidth bound, and the concurrency of the larger `parallel_blocks`
beats the even split by 4-7% on every row. Rejected with numbers (`~/p100-opt/log/C2b-notes.md`
3.2): "then the larger wave efficiency" (changes nothing at 8192, all of 64..112 have two rounds
and 112 the best wave fill), an acceptance band around the best wave efficiency (the useful
candidate sits at 57% wave fill, no band reaches it), a thin-tail test (keeps 8192, drops 12288 and
32768).

Per launch, tg (1 Q column, D=256, 2 kv heads, GQA 6), packed `ncols2 = 6` path: 61.51 -> 52.15 us
at n_kv 8192 (1.18x), 71.99 -> 68.17 at 12288, 90.54 -> 87.54 at 16384, 146.12 -> 143.71 at 32768;
unpacked `ncols2 = 2` path 36.87 -> 34.70 at 4096 (1.06x, `pb` 37 -> 32) at the price of 0.7% at
8192 and 2.0% at 12288 (`pb` 37 -> 32 there gives up 15% of the blocks to save one sixth of a
round; the model does not reach that path above 2560 any more). Everything with more than one Q
column is unchanged to 0.3%: 2, 4, 8, 32, 512 and 2048 columns at n_kv 4096/16384/32768 all measure
1.000. A `parallel_blocks` sweep over 32..224 (`log/C2b-pbsweep.log`) says the rule picks the
measured optimum at n_kv 8192, 12288 and 32768 and is 1% off it at 16384; the predictions written
before the build matched the measurement to under 1% on every row.

With the curve monotonic the GQA 6 gate of patch 36 comes down from `K->ne[1] >= 16384` to 2560 for
one Q column (`GGML_CUDA_FATTN_GQA6_MIN_KV_DEFAULT`): the packing is 0.96x at n_kv 2304, 1.10x at
2560 and 1.06x or better at every measured point above it (1.13x at 8192, 1.21x at 12288, 1.30x at
32768), i.e. it now runs from a context of about 2.3k instead of 16k. Against patch 36 as committed
the shipped launch is 1.21x at 2560, 1.12x at 4096, 1.21x at 5120, 1.12x at 8192, 1.19x at 12288,
1.04x at 16384, 1.02x at 32768. Two Q columns keep the search's `parallel_blocks`, so their curve
still dips (0.86x at n_kv 5632, where 4 of 84 blocks do the second KV round); their gate is
`max(knob, 7680)` (`GGML_CUDA_FATTN_GQA6_MIN_KV_NCOLS2`), above which every measured point is 1.13x
or better. With 4 kv heads (a single card) the packing goes from 0.88x to 1.14x at n_kv 4096 (the
tie-break takes that launch from 67.08 to 49.69 us) and reaches 1.41x at 32768; with GQA 12 from
0.77x to 1.00x at 4096 and 1.20x at 32768. The `K->ne[2] >= 2` clause is kept: with one kv head
the packing is 0.76x at 4096 but 1.09x at 16384 and 1.28x at 65536, so it wants a threshold of its
own (measured, not applied: a model would need a single kv head per GPU).

Model level: unchanged, and that is the arithmetic. `llama-bench -p 0 -n 64 -d 0,4096,8192,16384
-r 5` gives 31.88/31.91/31.54/30.92 t/s against 31.91/31.94/31.54/30.91 for patch 36, and
`-p 2048 -d 0,4096` 420.8/397.2 against 419.7/396.5, all inside the +-0.3% the two passes
reproduce. The model runs about 16 flash-attention launches per token (the token grows 0.61 ms
between d8192 and d16384 while the launch grows 38 us), so the 5.7 us saved per launch at n_kv 8448
is 0.29% of a 31.7 ms token. The value of the patch is the per-launch curve and the gate it
unlocks, not this benchmark; `pp` and the speculative widths are untouched by construction
(`ncols1` 16, 2, 4, 8).

Correctness: `test-backend-ops -o FLASH_ATTN_EXT` 2942/2942 in all three arms (new, patch 36, legacy),
full suite 14675/14675 on CUDA1 and 14674/14675 on CUDA0, where the one failure is
`MUL_MAT(type_a=iq1_s,m=16,n=1,k=4096)` at ERR 6.6e-4 against a 5.0e-4 tolerance, unrelated to
flash attention and flaky by construction (the suite seeds its tensors from `std::random_device`);
it passes on two reruns and on the other card with the same binary. `~/p100-opt/c2b/check6.sh` (22
shapes against the CPU backend, including the ones at and just above the new gate): NMSE 1.9e-6 to
2.1e-4, within a few percent of the legacy path's and usually slightly smaller, since the combine
now sums fewer and more even partial results. Perplexity `-c 2048 --chunks 10` identical (5.4367).
Greedy 128 tokens after a 5391-token prompt at `-c 8192`, which runs the packed kernel with the new
`parallel_blocks` throughout the generation (n_kv 5632): byte-identical to stock, to patch 36 and
to the legacy kernels.

Caveats: the rule fires on every one-Q-column `launch_fattn` call on Pascal (tile at any head size,
VEC) but was measured at D=256 only; Gemma 4's D=512 GQA 8 layers and D=128 models take it
unmeasured (C6), and the kill switch below is the answer if one of them regresses. The gate scan has
256-token steps up to 4096 and 4096-token steps above 8192, so a narrow dip between two measured
points is not excluded. `test-backend-ops` still has no small-batch GQA 6 case; `c2b/check6.sh`
covers the packed path.

Kill switches: `GGML_CUDA_FATTN_PB_TIEBREAK=0` restores the b10758 search; `GGML_CUDA_FATTN_TILE_LEGACY=1`
does that too and restores the b10758 kernels; `GGML_CUDA_FATTN_GQA6_MIN_KV=<n>` moves the gate
(16384 = patch 36, 0 = pack always, also with one kv head). Not done, with numbers: a tie-break for
two Q columns (that launch loses up to 14% between n_kv 4608 and 6656 but the naive rule costs 4-7%
there; needs a rule that knows how far the kernel is from bandwidth saturation); the one-kv-head
clause above 16384 (one line, its own protocol run); `nbatch_fa 32` as the other lever on the tail
granularity (5-8% slower per launch in C2, never measured together with `pb`). Rebase note: the
tie-break is one block at the end of the `else` (non-stream-k) branch of `launch_fattn`, and the
gate is the `gqa6_ok` lines of `launch_fattn_tile_switch_ncols2`; both files are upstream-churned,
and 36 and 38 touch the same lines (rebase them as a pair).

### 39 convert-vec

`ggml/src/ggml-cuda/convert.cu` (+76/-15), `dequantize.cuh` (+36/-8) and `common.cuh` (+10/-0). Plan
items A3' and A2. Two kernels around every cuBLAS call on GP100 ran at a third of the copy ceiling.
nsys at `-ub 2048` (Qwen3.8-27B UD-Q4_K_M, per graph evaluation per card, 4910 ms of kernel time):
`convert_unary` 463.6 ms in 1248 launches (9.4% of pp) moving 76.5 GB at 165 GB/s, and
`dequantize_block_*` 159.0 ms in 496 launches (3.2%) moving 31.0 GB at 195 GB/s, against the
560 GB/s device copy ceiling of `P100-HARDWARE.md`.

A3' replaces the one-element-per-thread kernel behind the contiguous entry point
(`convert_unary_cont_cuda`) with `convert_unary_vec<src_t, dst_t, nelem, cpy>`: `nelem` contiguous
elements per thread moved with `cpy`-byte transfers through the new `ggml_cuda_memcpy_n` in
`common.cuh` (the loop that `ggml_cuda_memcpy_1`'s own assert message asks for), a scalar tail loop
for `k % nelem` in the same launch, and a grid that covers the data instead of one block per 256
elements. The element expression is the unchanged `ggml_cuda_cast<dst_t>(x[i])`, so no rounding
moves. 4 elements per thread with 8-byte transfers won the sweep below; the host gate falls back to
the old kernel when either pointer is not 8-byte aligned (pool buffers always are). The
non-contiguous `convert_unary_cuda` and the `_nc` variants are untouched. All six instantiations of
the entry point take the new kernel, so the BF16 allreduce wire (`ggml-cuda.cu`, 99.5 ms per
evaluation per card) is covered for free.

A2 turned out not to be the item the plan described. One super block per warp with 8 warps per
block, byte-identical by construction (`threadIdx.y` selects the super block, every thread keeps
its element mapping), is a no-op on its own: q4_K 151 -> 153 GB/s, q5_K 214 -> 214, q6_K 329 -> 331,
iq4_xs 177 -> 192, q3_K 189 -> 176. What costs is the store: `dequantize_q4_K` has each of 32 threads
write `y[l]` and `y[l+32]` for l = 0..3 as eight 2-byte stores, so one store instruction writes
2 bytes every 8 across the warp. Issuing each contiguous group of 4 as one 8-byte transfer (same
values, same addresses; new `bool vec_store` template parameter on `dequantize_q4_K` and
`dequantize_iq4_xs`, default `false` so `getrows.cu` is unchanged) gives q4_K 151 -> 377 GB/s and
iq4_xs 177 -> 323, and the block packing then adds the rest: 460 and 341 GB/s, 3.04x and 1.93x per
call. q5_K only has 2 contiguous elements per thread and gains 1.04x, q6_K writes singles at a
stride of 32 and is already at 329 GB/s, q3_K loses from packing; all three keep their launchers.

Per-call sweep (standalone harness on the in-tree `convert.cu`, k = 10485760 = 5120x2048, GB/s
counting both directions):

    config                     f32->f16  f32->bf16  f16->f32  bf16->f32
    old, 1 element per thread    173         162        192       192
    nelem 4, cpy 8               544         536        494       494    <- shipped
    nelem 8, cpy 8               522         399        285       247
    nelem 8, cpy 16              544         540        417       418
    nelem 16, cpy 8              407         157          -         -
    nelem 4, cpy 8, 448 blocks   540         525        440       440

16-byte transfers (Pascal has `LDG.128`; `ggml_cuda_get_max_cpy_bytes()` returns 8 on sm_60) tie in
one direction and lose 15% in the other, so the tree's 8-byte convention stands and plan item C5
gets a data point. A bounded grid with a grid-stride loop, the usual shape for a streaming kernel,
loses 1-11%: the P100 retires 10240 blocks without trouble; what it could not do was retire 40960
blocks that move 1.5 KB each. Block size is flat from 64 to 1024 threads.

In the model (Qwen3.8-27B UD-Q4_K_M, 2x P100, `-sm tensor -fa on`, arms alternated, median of `-r 5`,
the f80d6db61 binaries as the base arm):

    pp2048 -ub 2048   base 420.82 (420.34-421.69) -> new 449.36 (449.17-449.70) t/s   +6.8%
                      A3' alone +5.55% (new against GGML_CUDA_DISABLE_CONVERT_VEC=1, 425.75)
                      A2  alone +1.22% (new against GGML_CUDA_DISABLE_DEQUANT_VEC=1, 443.93)
                      both switches set on the new binary: 420.06, i.e. base within the spread
    pp2048 -ub 512    base 235.06 (234.92-235.17) -> new 248.30 (248.19-248.34) t/s   +5.6%
                      A3' alone +3.18%, A2 alone +2.92% (the dequant work does not shrink with the ubatch)
    tg64 d0 / d16384  unchanged (31.92 -> 31.91 and 30.92 -> 30.91 with patch 40 off in both arms)

nsys per graph evaluation per card: kernel time 4909.8 -> 4560.1 ms (-7.1%); `convert_unary`
463.6 ms at 165 GB/s -> `convert_unary_vec` 147.2 ms at 520 GB/s (29% -> 93% of the ceiling,
547-551 GB/s = 98% on the f32 -> f16 direction); dequant 159.0 -> 109.9 ms at 195 -> 282 GB/s, which
is q4_K 458.3 -> 167.5 us per launch (168 -> 461 GB/s, 2.74x) and iq4_xs 457.9 -> 293.4 us
(212 -> 330 GB/s, 1.56x) with q5_K, q6_K, q3_K and iq4_nl unchanged as designed. The old
`convert_unary` does not appear in the capture at all, so the alignment gate passes on every call
of this model.

Perplexity 5.4367 in every arm (new, both kill switches, base and stock: identical to the last
digit) and 256 greedy tokens byte-identical to base at `-ub 2048` and `-ub 512`. Full
`test-backend-ops` 14675/14675 on CUDA0 and on CUDA1 (and on CUDA0 with both switches set); the
harness memcmps both new kernels against the old ones over 25 widths (every tail case), 6 type
pairs and 5 vector configurations plus the misaligned fallback: 0 mismatches. No new registers and
no spills (`convert_unary_vec` 17-29 registers against 23-24; `dequantize_block_sb` 22-30 against
23-28). Compute buffer sizes unchanged.

The plan's A3 one-off, measured the same day: `GGML_CUDA_CUBLAS_COMPUTE_TYPE=f32` (F32 compute, no
conversion pass, no F16 dequant target) gives pp2048 420.90 -> 272.13 t/s (-35.3%) and perplexity
5.4094 against 5.4367, so the halved HFMA2 rate costs far more than the passes it removes, and F16
accumulation in the shipped path prices at 0.50% perplexity.

Kill switches: `GGML_CUDA_DISABLE_CONVERT_VEC=1` (until b10758; the old `convert_unary` for the contiguous entry)
and `GGML_CUDA_DISABLE_DEQUANT_VEC=1` (per-element stores and one super block per block, i.e. the
launches of b10758). Not done, with numbers: q5_K needs a different index assignment inside
`dequantize_q5_K` for a 4-element store group, about 0.5% of pp2048 left there; `getrows.cu` could
ask for `vec_store = true` and get the same 1.9-3.0x on quantized get_rows, which this model does
not use. Rebase note: one kernel and one launcher template in `convert.cu`, two `if constexpr`
branches in `dequantize.cuh`; both files are upstream's with modest churn.

b11436 notes: upstream #29155 ("convert contiguous tensors four elements at a time") gave
`convert_unary_cont_cuda` its own vectorized kernel. Against it on the P100 (Qwen3.8-27B pp2048 at
`-ub 2048`, n=15): this patch's convert 452.75 [452.28-453.40] t/s, upstream's 453.37 [452.70-454.13].
No gain, so the convert half (A3') is dropped: `convert_unary_vec`, its two defines and
`GGML_CUDA_DISABLE_CONVERT_VEC` are gone and the entry point is upstream's code again. The dequant half
(A2) stays: 453.54 [452.70-456.06] against 448.41 [446.88-449.30] with `GGML_CUDA_DISABLE_DEQUANT_VEC=1`
(+1.14%). `ggml_cuda_memcpy_n` in `common.cuh` stays, A2 uses it.

### 40 norm-cache-5120

`ggml/src/ggml-cuda/norm.cu` (+17/-6). Plan item E5. Patch 17's register cache in `rms_norm_f32`
drops the second read of the row when the row fits in `max_cache` values per thread, and its limit
was 4, i.e. `ncols <= 4096` for the `<1024>` instantiations. Qwen3.8-27B is n_embd 5120, so on this
model the cache never fired: nsys at tg shows `rms_norm_f32<1024, true, false, true>` (the patch 19
pre-add form) 129 times per token per card at 10.2 us, 4.3% of the token's kernel time.

`max_cache` becomes the last template parameter with default 5, so every existing reference
(`rms_norm_f32<256, true>` and friends) still compiles, and one 12-line launch helper picks between
`<..., 5>` and `<..., 4>` from a single static env read; the four `<1024>` launch sites become
one-line calls to it, none is duplicated. `l2_norm_f32` keeps its own limit of 4: it runs at
block_size 32 and ncols 128 on this model, exactly 4*32, so its cache already fires.

Registers are unchanged, 30/31/31/32 for the four `<1024>` instantiations before and after, no
spills (1024 threads leave 64 registers for one block per SM, so 6 or 8 would also fit; 5 is what
5120 needs, and a larger limit makes the unrolled prologue run predicated-off iterations on every
narrower cached row).

    test-backend-ops perf -b CUDA0 (us per run, legacy -> new)
    RMS_NORM       4097 x 1     5.12 -> 3.86  1.33x      4097 x 2048  149.59 -> 131.56  1.14x
    RMS_NORM       5120 x 1     6.33 -> 3.89  1.63x      5120 x 2048  201.47 -> 162.24  1.24x
    RMS_NORM       6144 x 1     6.67 -> 6.66  1.00x      6144 x 2048  254.20 -> 252.65  1.01x
    ADD_RMS_NORM   5120 x 1     6.34 -> 3.88  1.63x      5120 x 2048  202.27 -> 162.82  1.24x

4097 gains too (it was above 4*1024, so patch 17 never cached it either); 6144 is above 5*1024 and
does not move in either arm. Upstream `test-backend-ops` covers RMS_NORM at n = 64, 1025, 33, 132
and 260 only, so nothing between 4096 and 5120 was tested; the widths above were measured with
temporary local cases (eval and perf) that are not part of the patch.

In the model: nsys at tg has the kernel at 10.2 -> 8.8 us per launch, 129 launches per token per
card, 1.31 -> 1.14 ms of the token's 30 ms of kernel time (4.34% -> 3.81%); rms_norm over all shapes
1.59 -> 1.41 ms. llama-bench, arms alternated, two passes each:

    tg64 d0       31.91/31.90 -> 32.11/32.09 t/s   +0.63%   (f80d6db61 binaries 31.92)
    tg64 d16384   30.91/30.93 -> 31.10        t/s   +0.61%   (f80d6db61 binaries 30.92)
    pp2048        unchanged (the pp shape gains 1.24x on the kernel, which is 0.9% of pp kernel time)

Perplexity 5.4367, identical to base and stock; 256 greedy tokens byte-identical at `-ub 2048` and
`-ub 512`; full `test-backend-ops` 14675/14675 on CUDA0 and on CUDA1.

Kill switch `GGML_CUDA_NORM_CACHE_LEGACY=1`: the 4-value limit of patch 17. Rebase note: patches 17,
19 and 40 all live in the `rms_norm_f32` kernel and its launchers; rebase them as a group.
b11682: rewritten inside upstream's channel/sample grid-stride loop (#28175), see the rebase section;
patch 46 adds the `grid_loop` template flag to the same kernel. b12212: #29720's float4 path takes the
plain 5120/5376-wide norms with a register cache of its own; 40's limit now applies to the scalar
`<1024>` kernel only, i.e. 19's pre-add norms and rows the float4 path refuses (rebase section).

### 41 mmvq-k-f16-range

`ggml/src/ggml-cuda/mmvq-k-f16-sm60.cu` (+69/-6). Plan item B4d, a correctness fix for patches 32/33:
on Gemma 4 31B UD-Q4_K_XL the HFMA2 K-quant matvec produced nan logits at every matvec width (C6:
perplexity nan at `-ub 1`, chat output `<unused49>`, `GGML_CUDA_DISABLE_MMVQ_F16_K=1` needed at
-19% tg), while the cuBLAS arm was exact and Qwen3.8-27B never showed it.

The kernel's numerics comment justified the F16 accumulation with `a' = a/amax`, so `|q*a'| <= 15`
and 16 products fit one half2. That bound is a 4-bit one. Q6_K expands to `q` in -32..31 and its
sub-block scale is an int8 that reaches -128 (`quantize_row_q6_K` sets `iscale = -128/max_scale`, so
the largest sub-block of nearly every block gets exactly -128), and a Q6_K lane owns 4 sub-blocks,
i.e. 4 accumulators of 8 products each. So `T = sum_j acc_j*sc_j` reaches 4*8*32*128 = 131072 and
`hs = T.low + T.high` 262144, against a half maximum of 65504. Q4_K and Q5_K stay inside range
(240*63*2*2 = 60480, 8% of margin). IQ4_XS is the second type over: its weights come from
`kvalues_iq4nl` (|v| <= 127), its lane accumulates 16 products and its scale is `ls - 32`, so
2*16*127*32 = 260096.

Measured, not argued: `GGML_A16K_CHECK=1` names the first call whose dst is not finite, together
with the non-finite count of src1 and the per-block amax stats, and it points at
`blk.44.attn_v.weight` (q6_K, k=5376, 21 blocks, 17 columns) with `dst[652]=inf`, `src1_bad=-1`,
amax between 0.84 and 557, no zero, denormal or out-of-half amax; every offender after it is a Q4_K
call that already receives a non-finite src1. A temporary per-thread maximum of |hs| in the Q6_K
epilogue grows layer by layer over the same prompt (blk.0 19504, blk.1 29248, blk.31 34048, blk.36
41408, blk.42 55808, blk.43 62336) and first crosses 65504 at 71552 on exactly that tensor, so the
model needs 44 layers of Gemma's growing residual to reach the limit and Qwen's shapes never do.
That also explains C6's "Q4_K and Q6_K are both needed": the inf is produced by Q6_K but the value
that overflows depends on the activations the Q4_K matvecs of the layers before it produced.

The fix is 6 lines in the two epilogues that are over the bound: the sub-block scale is multiplied
by 1/8 (one `__hmul2` per packed pair, so 2 per row per block step) and d by 8 (one `__hmul`). Both
factors are exact powers of two and they cancel, so the half that `__hmul(hs, d)` produces is bit
for bit the one the unscaled math produced wherever the unscaled math did not overflow, and the
intermediates drop to |T| <= 16384 and |hs| <= 32768, half the limit at the worst case. Q4_K and
Q5_K keep their instruction count. The alternatives were worse: an FP32 epilogue costs ~14 ops per
row and column per block step instead of 3, and scaling the activations in the quantizer is free but
pushes small activations into half denormals and loses byte identity.

Cost, Qwen3.8-27B: tg64 d0 32.117 -> 32.090 t/s (-0.08%), pp8 -0.23%, pp32 -0.33% (pp4 inside its
own 5% arm spread); perplexity 6.2366 at `-ub 1` and 5.4074 at `-ub 8` in both arms to four
decimals; 256 greedy tokens byte-identical. Gemma 4 31B: nan gone, 64 greedy chat tokens
byte-identical to stock, perplexity identical to stock on the cuBLAS arm (16907.5661) and finite
(25324.9381) where the branch was nan, tg64 d0 28.79 -> 28.66 t/s (-0.46%, 1.634x stock against
1.328x with the kill switch). KL divergence against stock logits saved at `-ub 1` over 4 wikitext
chunks: mean 0.192, 99th 3.81, top-1 89.49%; the same protocol with the matvec switched off gives
0.172 and 90.81%, so the F16 accumulation itself is worth 0.020 KLD and 1.3 points on this model
and 0.000056 KLD and nothing measurable on Qwen (0.000438 against 0.000382, top-1 99.22% against
99.05%). Full `test-backend-ops` 14675/14675 on CUDA0 and CUDA1, `-o MUL_MAT` 1253/1253. ptxas: no
spills anywhere, 75 of 534 instantiations move, the shipped Q6_K configs 126 -> 124 (width 1),
255 -> 252 (width 2) and 149 -> 148 (width 3) registers.

No kill switch of its own: it is a bug fix and the existing `GGML_CUDA_DISABLE_MMVQ_F16_K` and
`..._TYPES` still turn the whole path off. New debug knob `GGML_A16K_CHECK=1` (off by default):
after every launch it synchronizes, copies dst, src1 and the per-block amax array to the host and
prints the first 8 calls whose dst is not finite with the non-finite count of src1 and the amax
stats. Run it, plus a chat greedy sample, on every model that is new to the branch (plan gotcha 31).
Not done: the F16 accumulation is still what it is, so a model with wider activation swings than
Gemma's can lose more top-1 than the 1.3 points measured here; a per-model accuracy gate is not part
of this patch.

### 42 norm-cache-5376

`ggml/src/ggml-cuda/norm.cu` (+3/-3). Plan item E5b: `max_cache` 5 -> 6 in the template default and
in the `<1024>` launcher, so a row up to 6144 columns is held in registers and Gemma 4's n_embd 5376
norms stop reading the row twice (patch 40 stopped at 5120). tg64 d0 28.630 -> 29.075 t/s on Gemma
(+1.56%, it norms 4 times per layer over 60 layers), unchanged on Qwen (32.08 t/s, its 5120 rows
were already cached and the extra iteration is predicated off), `test-backend-ops -o RMS_NORM`
51/51, Qwen greedy 256 tokens byte-identical. Registers 30/31/32 as before with one instantiation
at 32 instead of 31, no spills. `GGML_CUDA_NORM_CACHE_LEGACY=1` still gives the 4-value limit of
patch 17. b11682: moved with 17/19/40 into the #28175 loop (rebase section). b12212: scalar path
only, like 40 (#29720, rebase section).

### 43 sampler-prefilter-grammar

`common/sampling.cpp` (+5/-3). Plan item I1: the patch 13 prefilter is gated on
`!(grammar_first && grammar_should_apply(gsmpl))` instead of `!grammar_should_apply(gsmpl)`; the
reasoning-budget FORCING clause is unchanged. Any request with `tools` and `tool_choice` auto
carries a lazy grammar from the chat template, which switched the prefilter off for every token
(with thinking on: for every token after the thinking block), and that is the production request
shape of a coding harness, so patch 13 was not running where it matters. Measured on Qwen3.8-27B
Q4_K_M through the server (temperature 0, 512-token replies, 5 alternated server starts per arm,
default sampling from the GGUF: top_k 20, penalties off, so `pf_nkeep` 20 of 248320): plain chat
30.92 vs 31.38 ms per token with the prefilter on vs off (+1.45% tg; +3.42% under `--spec-type
draft-mtp`, where sampling runs once per draft position); a tools request with thinking off ran
at 31.44 ms in both arms before this patch (0 of 512 samples prefiltered) and at 30.98 ms after it
(512 of 512, +1.47%); plain chat unchanged (+0.01%).

Why it is exact: the server (and everything on the branch except the draft-side samplers in
`common/speculative.cpp`) leaves `grammar_first` false, so the grammar runs after the chain as
rejection sampling. The prefilter hands the chain a superset of the top-k set, so the same token
is selected with the same RNG draw; if the grammar rejects it, the resample path rebuilt the whole
vocabulary before this patch already, so both arms resample from identical candidates. With
`grammar_first` true the grammar masks tokens before top-k and the prefilter stays off as before.
Gates: 512-token replies (content and reasoning_content) and two real tool calls (8 coding-tool
schemas plus `get_weather`) byte-identical between the untouched and the patched library; the
grammar rejected nothing in any measured request (resample count 0). No switch of its own:
`LLAMA_SAMPLER_PREFILTER=0` disables the prefilter as a whole. Measured alongside: sampling plus
server bookkeeping is 0.054 ms per token with the prefilter live (server 30.928 vs llama-bench
30.874 ms per token at d128), so plan item I2 needs no work.

### 44 cublas-src0-chunk

`ggml/src/ggml-cuda/ggml-cuda.cu` (+93/-14). Plan item A4 (and H2): in
`ggml_cuda_mul_mat_cublas_impl` a quantized src0 is converted to a compute-type copy of the whole
matrix in the CUDA pool. The VMM pool never returns physical memory, so one wide LM-head GEMM
raises the high-water mark for the rest of the process (plan gotcha 17). Above
`GGML_CUDA_CUBLAS_CHUNK_MB` (default 256) the copy is now done in row chunks of src0, which is the
M dimension of the GEMM: one pool buffer of that size is reused, and each step converts its rows
and multiplies them into rows `[i01, i01+nrows)` of every dst column (`dst_ptr + i01`, ld `ne0`).
Only the two non-batched branches are split, only when a conversion happens at all, only for a
contiguously allocated src0 whose row stride is `ne00`; there `ne12 == ne13 == 1` and the asserts
make `ne02 == ne03 == 1`, so src0 is a single 2D matrix and a row chunk is one byte range. The
batched branches, the `convert_nc` path and `mul_mat_id` keep the whole-matrix copy. `dst_temp`
stays full size with one closing `to_fp32` pass. `nrows_chunk == ne01` is the single upstream call,
so the kill switch is exact.

Measured on the server (both cards, `-sm tensor -fa on -b 2048 -ub 2048`, A/B by env var on one
build). The pool high-water at a 65-column verify batch drops 1280 -> 324 MiB per card on
Qwen3.8-27B Q4_K_M (-956) and 2774 -> 342 MiB on Gemma 4 31B (-2432; its LM head is the tied
`token_embd.weight`, which the meta backend does not row-split, so each card converts all 2688
MiB). The `cuMemCreate: out of memory` abort inside this function (Qwen at `-c 200000`, Gemma at
`-c 65536`, both on a 65-column `--spec-type ngram-mod` verify batch) is gone, and the largest
`-c` that survives such a call goes 190000 -> 215000 (+25000 tokens, at 351 MiB per card per
10000 tokens). It aborted the whole server, not the request.

When it does not fire (2026-09-08): the recorded production line (`--spec-type draft-mtp
--draft-p-min 0`, draft `n_max` 3 by default, so a verify width of 4) never sends the LM head to
cuBLAS at all - 0 chunked calls at `-c 160000`, memory identical in both arms (15917 MiB per card
after a wide request), no OOM either way. MTP itself costs 1642 MiB per card for its second
context (13873 -> 15515 after load), which leaves 467 MiB free and is why raising the draft width
past the Q6_K ceiling of 32 needs this patch.

Speed: pp512/pp2048/tg64 unchanged at d0 and d16384 (largest delta 0.13%, inside the 0.28%
pass-to-pass spread of the off arm), because nothing else on these models is above the threshold.
Where it does fire the split is faster, not slower - cuBLAS picks a better kernel for tens of
thousands of rows than for 124160: the LM head at 65 columns 38.8 -> 36.4 ms per card, at 2048
columns 253.9 -> 227.4 ms, perplexity 5.27 -> 5.24 s per pass. The threshold must stay above the
largest other weight: 64 MiB costs 3.3% of pp2048 and 32 MiB 10.9%, and per call 3.5-5.4% on the
ffn_gate/up orientation and 1.6-2.6x on `ffn_down` (long k, few rows: M per chunk falls to
1560-3120 and cuBLAS loses more on the kernel than the split saves). 256 is the smallest round
value that leaves every non-LM-head weight of the three branch models unsplit in both split modes
(largest 220.5 MiB, one Gemma ffn matrix on one card).

Gates: `test-backend-ops -o MUL_MAT` 1253/1253 on both cards with the default and with
`GGML_CUDA_CUBLAS_CHUNK_ROWS` 8/32/128/512/1440 combined with `GGML_CUDA_MMVQ_MAX_COLS_SM60=8`
(45 split calls over 23 quantized types, remainder chunks included); `MUL_MAT_ID` 880/880 with 0
split calls. Per-chunk perplexity identical in both arms (`Final estimate PPL = 5.0730 +/-
0.12923`). Greedy server text through 37-65 column split LM heads byte-identical on both models
(1412 and 1432 bytes), draft acceptance identical. Not bit exact: KL divergence of the chunked
arm against the kill-switch arm is mean -1.2e-5 / max 1e-6 with the same top-1 token for 100% of
positions and PPL(Q)-PPL(base) -0.000081, because cuBLAS selects a different kernel for the
smaller M. That is the F16 rounding floor, not an index error: the forced-chunk suite covers the
indexing directly, and at `CHUNK_ROWS=1` (M=1 per GEMM) cuBLAS degrades far enough that
`MUL_MAT(mxfp4, m=2880, n=32, k=2880)` misses the 5e-4 tolerance at 3.8e-3 - chunks must keep M
in the thousands, which the MiB rule does.

b11682: upstream #29442 chunks F32-compute F16/BF16 src0 above 512 MiB in the caller and passes a dst
leading dimension `ldc`; 44's GEMMs use `ldc` now and the two splits compose (rebase section).

### 45 meta-scratch-free-gen

`ggml/src/ggml-backend-meta.cpp` (+11/-2). A bug fix for the gist, found on b11436 by
`test-llama-archs`, which now covers more architectures and frees and creates models in a row:
it crashed on a Meta row in 4 of 15 full runs (SIGSEGV through a garbage function pointer, from
`ggml_backend_meta_buffer_set_tensor` <- `ggml_backend_sched_graph_compute_async`, at a different
architecture each time) and the b10758 branch aborted in 1 of 4 on the same path; stock upstream
passed 6 of 6. The gist's thread-local scratch pools validate an entry by comparing the tensor
struct, and that still matches when a freed meta buffer's address and the tensor's address are
reused by the next model, so a shard of the freed buffer is used. The patch adds a global counter
that `ggml_backend_meta_buffer_free_buffer` bumps, and a pool compacts (as it does when its arena
fills) when the counter moved since its last reset. Entries are recreated on demand, so the cost is
one re-registration per tensor after a free; production frees meta buffers only at load and
shutdown. 8 of 8 full `test-llama-archs` runs clean with the fix (validated as an isolated
`libggml-base` first, then in the branch build, see the change log). No kill switch.

### 46 norm-gdn-decode

`ggml/src/ggml-cuda/norm.cu`, `ggml/src/ggml-cuda/gated_delta_net.cu` (+45/-11). Written on b11682 for
the decode loss the rebase brought (tg -1.35% Qwen Q4_K_M, -0.97% Q6_K with q8_0 KV, -0.61% Gemma 4
against `p100-b11436`), which an nsys census traced to two upstream changes:

- #28175 runs `rms_norm_f32` as a grid-stride loop over channel and sample. The loop state raises the
  1024-thread instantiations from 30-32 to 39-56 registers, so one block fits per SM instead of two,
  and costs ~0.5 us per single-row call (5120x1: 4.58 us against 3.96). The kernel gets a `grid_loop`
  template flag; `rms_norm_f32_launch_1024` takes the loop variant only when `nchannels` or `nsamples`
  is above 65535 (the launcher clamps grid y/z there), otherwise the body runs once and returns without
  the trailing `__syncthreads()`. Registers back to 30-32, same arithmetic and order (output hashes
  equal, including clamped-grid shapes with 70000 channels that take the loop).
  `GGML_CUDA_NORM_GRID_LOOP=1` forces the loop variant.
- #30087 gives each GDN warp four state columns. With patch 24's folded state gather the decode kernel
  takes 16.6 us per call on sm_60 against 11.9 us with one column (the b11436 layout, 88 registers
  against 55); for prompt batches four columns are faster (one column everywhere cost pp512 -0.8% and
  pp2048 -1.6%). The launcher is templated on the column count, and a dispatcher picks one column
  when `n_tokens <= 8` (tg, MTP verify) on `cc < GGML_CUDA_CC_VOLTA`, upstream's four otherwise
  (b12949: only without a replay and up to 2 tokens, below).
  `GGML_CUDA_GDN_COLS_PER_WARP=1|4` overrides; 4 restores upstream's reduction order (and so stock
  output at decode), 1 the b11436 one.

Measured against the rebased branch without it, 2x P100, `-sm tensor -fa on`, median of 10 alternated
runs: Qwen3.8-27B UD-Q4_K_M tg128 32.11 -> 32.39 (+0.87%), UD-Q6_K q8_0 tg128 24.38 -> 24.56 (+0.74%),
Gemma 4 31B tg128 29.11 -> 29.15 (+0.17%), pp512/pp2048 +0.14% to +0.23%. Against `p100-b11436` that
leaves Q4 -0.49%, Q6 q8_0 -0.24%, Gemma -0.48% (Gemma has no GDN; the rest of its loss is outside
the norm kernels). Census: decode pre-add norm 9.21 us (rebased 9.87, b11436 8.91), GDN 12.42 us.
Confirmed in the validation session (2026-11-09, same-session alternated bench): tg128 32.42 vs 32.10
(+1.0%), tg128 at depth 16384 31.19 vs 30.86 (+1.07%), MTP chat on the production line +1.14% at equal
acceptance (-0.18% from `p100-b11436`, was -1.3%). Gemma's remaining gap to b11436 (+1.2% kernel time
per token) is NCCL all-reduce launches, `mul_mat_vec_k_a16` and the 256-thread norms and
`rms_norm_mul_rope`, which keep upstream's loop; not pursued (each under 0.4%).

Numerics: the norm part changes nothing. The GDN part changes the reduction order at decode on
Pascal, so the stock-math switch set for greedy comparisons gains `GGML_CUDA_GDN_COLS_PER_WARP=4`
(test checklist). Validation: change log 2026-11-09.

b12212: the no-loop variant covers the scalar 1024-thread kernels only; #29720's float4 1024-thread
kernels keep upstream's loop (giving them the no-loop variant cost Gemma 4 0.14% tg, rebase section). The
GDN part is unchanged.

b12949: the commit also carries the no-loop launch of the float4 1024-thread pre-add (from 19b, folded into
19 on this base; 46 introduces `grid_loop`). The kernel is templated on the data type (#32135) and the GDN
dispatcher sees #31669's replay flag. Patch 24 is gone, so the 16.6 vs 11.9 us above was measured with a
state gather that no longer exists. Re-measured on b12949 (Q4_K_M steady decode, state read in place): one
column per warp 9.99 us, four columns (`GGML_CUDA_GDN_COLS_PER_WARP=4`) 11.94 us per launch, 48 launches per
token; tg128 33.67 vs 33.49 t/s (-0.53% with the knob, the ranges of 10 runs do not overlap).

Under MTP the picture turned: #31669 replays the pending tokens inside every GDN launch of a verify step,
and there one column took 30.83 us against 22.15 with four (MTP census, Q6_K q8_0, 48 per verify step per
card), costing the production line ~0.9%. The dispatcher was changed in the same commit (validation fix,
2026-12-03, `~/p100-opt/b12949/REPORT-fix46.md`): one column only without a replay and for up to 2 tokens
per sequence. Sweep on a P100, 24 heads of S_v 128 per card (Qwen3.8-27B under `-sm tensor`):

| tokens per sequence | 1 | 2 | 3 | 4 | 8 |
|---|---:|---:|---:|---:|---:|
| no replay, real model (nsys of Q4_K_M pp1..8, us one / four columns) | 10.93 / 12.08 | 12.75 / 13.16 | 15.08 / 14.74 | 17.21 / 16.14 | 27.05 / 22.27 |
| no replay, test-backend-ops perf (ratio of times, one / four columns) | 0.920 | 1.000 | 1.050 | 1.074 | 1.192 |

With a replay (4 new tokens, 1-4 replayed, keep) one column takes 1.17-1.44x the four-column time; it wins
only with nothing to replay, a count that lives on the device and that the launcher cannot see. 2 tokens is
a borderline call (a tie in test-backend-ops, 3% in the model; `n_tokens <= 1` would do as well). Result:
MTP verify GDN 48 x 21.93 us (stock 21.73); MTP production line +0.91% (requests with identical text and
acceptance, fix x4 against the previous rule x3: 53.56 / 48.82 / 54.90 vs 53.17 / 48.29 / 54.40 t/s; same
texts and acceptance as `GGML_CUDA_GDN_COLS_PER_WARP=4`); tg128 unchanged (Q4_K_M 33.59 vs 33.60, Q6_K q8_0
25.09 vs 25.09), plain decode still one column (10.11 us). `test-backend-ops -o GATED_DELTA_NET` 94/94 on
both cards, also with the override at 1 and at 4; `test-llama-archs` 3/3. Measured only for Qwen3.8-27B's
shape: KDA, other head sizes and n_seqs > 1 get the same rule unmeasured, as before.

b13263: #33868 launches its GDN prologue kernel from the launcher 46 templates on the column count. The merge
was clean but kept upstream's constant (4 columns) in that launch, on 46's one-column grid; fixed in the
commit (rebase section). The production lines never reach the prologue (`-sm tensor`).

### 47 state-prefault

`common/common.h`, `common/common.cpp`, `tools/server/server-task.cpp` (+28/-4). Written on b12212 for
an upstream slowdown that the validation found. #30137 stores the checkpoint and prompt-cache state
in `common_state_data`, a `std::vector` with a no-init allocator, so a `resize` no longer touches the
new pages. Their first touch then happens inside `llama_state_seq_get_data_ext`'s device-to-host copy
into pageable memory, and on this host that is slower than zero-filling first. A fresh checkpoint of
Qwen3.8-27B's 149.6 MiB recurrent state took 173-182 ms on b12212 against 104-108 ms on b11682, and a
recycled one (patch 37) 93-99 ms. Every follow-up paid that until the checkpoint list was full: the
j6 chain's prompt phase was 500.5 ms against 426.4 on `p100-b11682`. Stock pays it too.

`common_state_data_resize()` resizes and zero-fills the grown part, as the zero-initializing vector
did before #30137. It is used for the checkpoint target and draft data (`update_tgt`, `update_dft`)
and for the two prompt-cache entry buffers (`server_prompt_cache::alloc`). A buffer recycled at the
same size (37) is not touched again. Kill switch `LLAMA_STATE_PREFAULT=0` (read once): upstream's
uninitialized resize.

Measured on the branch build, two runs each with and without the kill switch
(`~/p100-opt/b12212/v2/REPORT.md`). Replies, prompt_n, cache_n and RSS were identical in every case.

- **Without MTP** (j6 chain, Q4_K_M, F16 KV): the follow-up prompt phase took 426.5-427.0 ms against
  501.3-501.7 ms (-15%). Fresh checkpoints took 106-107 ms against 180 ms. Recycled checkpoints took
  99 ms either way.
- **Production line** (Q6_K, q8_0 KV, MTP): the gain is small. Fresh checkpoints took 106 ms against
  111-112 ms, and the 78-token follow-ups 938 ms against 943-944 ms (-0.5%). On the Q4 line with MTP
  on, the figures were 106 against 111 ms and 512 against 517 ms.
- **Prompt-cache saves**: no effect (save part 291.6 against 293.9 ms). The `server_prompt_cache::alloc`
  call is kept so that both kinds of state buffer behave the same. On b12949 `server_prompt_cache` lives in
  `tools/server/server-slot-sched.cpp` (#32154), and so does that hunk.

The first touch of a fresh 150 MiB buffer costs ~74 ms of page faults on this host, wherever it
happens (CPU probe). Without MTP, a checkpoint creation waits ~70 ms for the GPU (recycled: 99 ms,
against 30 ms with MTP). The memset runs while that wait is still pending, so it is hidden. With MTP
there is no such wait, so the memset stays on the critical path. On that line #30137 only costs
the ~5 ms that a fault inside the device-to-host copy costs over a memset fault. The prompt-cache
save runs with the GPU idle, so nothing hides the memset there either. Moving the remaining cost
needs huge pages (plan deferred item THP1), not a prefault.

Since patch 48 the default prefault is `madvise(MADV_POPULATE_WRITE)` instead of the memset
(`LLAMA_STATE_PREFAULT=2`; `1` is this section's memset, `0` still turns the prefault off).

### 48 state-thp

`common/common.h`, `common/common.cpp` (+186/-10). Plan item THP1, written and measured on 2026-11-11
(`~/p100-opt/thp1/REPORT.md` on krk-lab). It moves the cost that patch 47 could only shift: the first
touch of a fresh state buffer in 4 KiB pages, ~74 ms per 150 MiB on this host, which lands on the
follow-up latency whenever MTP is on.

- `common_state_data` uses `common_state_allocator`. On Linux, a buffer of at least 32 MiB gets its
  own `mmap` at a 2 MiB-aligned address, rounded up to 2 MiB. It is madvised `MADV_HUGEPAGE` only
  while `/proc/buddyinfo` lists at least twice the buffer in free blocks of 2 MiB or more. Smaller
  buffers (the 24-25 MiB draft states, non-recurrent models) and other platforms keep `std::allocator`.
  The choice depends only on the size and the switch, so the allocator is stateless and free always
  matches alloc. Moving buffers between checkpoints, 37's spare and prompt-cache entries (#30137) only
  moves the pointer.
- `common_state_data_resize()` prefaults with `madvise(MADV_POPULATE_WRITE)`. The kernel then maps
  the pages without a user-space pass over them, and it falls back to 47's memset where the call fails
  (kernels before 5.14).
- Why the guard: THP runs `defrag=madvise` here. A huge-page fault that finds no free 2 MiB block
  then reclaims and compacts memory synchronously. With the model file filling the page cache (mmap
  load) and no guard, fresh checkpoints took 0.6-1.8 s and follow-ups up to 2.2 s (2908-5552
  compaction stalls per chat chain). With the guard, a full page cache only means 4 KiB pages plus
  populate. `--load-mode dio` keeps the model out of the page cache, so the guard rarely declines on
  the production line (README section 3).

Measured on krk-lab. The Q4 rows are the j6 chain with MTP (Q4_K_M, F16 KV, 23.5k-token chat, two
runs each). Production is Q6_K, q8_0 KV, MTP, the `pcache.py` scenario. Times in ms; outputs, prompt_n
and cache_n are identical to the base in every run.

| case | fresh checkpoint | follow-up | prompt-cache save part |
|---|---:|---:|---:|
| base (47, memset) | 104.5-105.4 | 510.6-511.2 | 282.7-286.7 |
| 48, memory free | 53.2-54.6 | 459.6-460.5 | - |
| 48, page cache full (the guard declines: 4 KiB + populate) | 69-72 | 475-478 | 200.8-204.3 |
| 48, production with `--load-mode dio` | 53.4 | 883.5 (base 934-937) | 171.2 |
| unguarded huge pages, page cache full (`LLAMA_STATE_THP=2`) | 80-961 median, up to 1807 | 487-1359 median | - |

- Recycled checkpoints stay at 30 ms (with MTP) or 99 ms (without) in every arm.
- Without MTP, 47's -15% holds: 422.6 ms against 423.8 for the base, and 501.5 with 47 off.
- Huge pages also make reads faster. A prompt-cache load takes 82-85 ms instead of 97-100, and a slot
  restore 326-328 ms instead of 403.
- Production start: GPU memory unchanged (15785 MiB per card after load, peak 16013-16015). Host RSS
  is +1-2 MiB; rounding to 2 MiB costs +0.35 MiB per 150 MiB checkpoint and at most 2 MiB per
  prompt-cache entry. `--cache-ram` counts `size()`, so RSS can exceed it by at most 0.5%.

Switches (read once): `LLAMA_STATE_THP=0` keeps `std::allocator`. With `LLAMA_STATE_PREFAULT=1` as
well, that is exactly patch 47; this was checked (run X0 = base). `LLAMA_STATE_THP=2` madvises without
the guard and is for measurements only.

### 49 meta-scratch-data-only

`ggml/src/ggml-backend-meta.cpp`, host, `-sm tensor` only. A bug fix for the gist, found in the Qwen4-35B-A3B
bring-up (2026-12-04, `~/p100-opt/q4b/REPORT.md`, validation `~/p100-opt/p49/REPORT.md`).

The gist answers graph-external accesses to a meta tensor (`memset_tensor`, `set_tensor`, `get_tensor` and the two
async variants) through a thread-local scratch pool of per-device shard tensors, 16*1024 slots per shard context,
compacted when it is more than 3/4 full. Registering a tensor in it also registered its whole src graph, recursively:
`init_tensor_impl` resolves `src[]` through the same container. The server reads the MTP hidden states
(`t_h_nextn`) of every decode back to the host. After each graph rebuild that read rebuilt every node behind the
tensor in the pool, 6744 nodes for Qwen4 with MTP (5390 without), while compaction guarantees only 4096 free slots.
`llama-server` on `-sm tensor` with draft-mtp aborted at the first decode of request 1 with `GGML_ASSERT(obj_new)`
("not enough space in the context's memory pool, needed 6029680, available 6029312"), in 2 of 3 loads. Stock has no
such pool and ran all requests. Qwen3.8 never overflowed (smaller graph), and upstream's own feared abort under
`-sm tensor` with MTP (the k-pool view, b12974 rebase section) did not happen at all.

The fix: scratch pools are `data_only`. A registration there resolves the view chain (the data pointer needs it)
and leaves `src[]` empty; all five users of the pool only copy data. A read then takes a handful of slots.

Kill switch: `GGML_META_SCRATCH_SRC=1` (read once) registers the src graph again; with it the abort comes back
exactly as before (same assert, same sizes).

Validated on krk-lab: 0 warnings; `test-llama-archs` 604/604 three times, and with the kill switch. The Qwen4 production
line (`-sm tensor` + MTP, `-c 98304`, `--cache-ram 8192`: requests 0-6, an 88256-token fill, 4 follow-ups including
a RAM-cache restore) on two loads: no abort, byte-identical in all 12 requests (text, predicted tokens, acceptance),
t/s within 0.3%. Request 0 equals the pre-fix build's. Qwen3.8 Q6_K MTP smoke: the four results of the b12974
validation, t/s level (ratio 0.9999), VRAM unchanged. On Qwen4 request 0 is +0.3-0.4% faster (less host work per
decode).

### 50 mmvf-pascal-knob

`ggml/src/ggml-cuda/mmvf.cu`. A kill switch for patch 05, which has none: `GGML_CUDA_MMVF_PASCAL_LEGACY=1` (read once)
returns upstream's `ne11 <= 3` for F32 src0 on pre-Turing NVIDIA, so 4-8 columns go to cuBLAS as in stock.

Why: on Qwen4-35B-A3B the four-switch stock-math set did not reproduce stock on the server's MTP path (request 0 of
the bring-up smoke differed at byte 315), while perplexity was identical. Qwen4's MoE router is an F32 matmul. With
MTP's 4-column verify batch, and the server's 4-token prompt tail (`[n-4, n)`, section 35), 05 runs it on `mmvf` where
stock runs cuBLAS SGEMM. `--spec-draft-n-max 2` alone cannot take 05 out, because of the prompt tail. With the knob
added (the five-switch set), the branch equals stock in all 7 requests (text, predicted tokens, acceptance), and on
identical output it is 14-20% faster than stock on MTP decode. `test-backend-ops -o MUL_MAT` passes 2845/2845 with
and without the knob. Default behaviour is unchanged.

### 51 qwen4-mtp-hnorm

`src/models/qwen4exp.cpp`. Qwen4's MTP head normalizes the hidden state of the main model before it projects it
(`nextn.hnorm`, an RMS norm over hc streams of n_embd values). Up to b12974 each stream had its own RMS. #33778
(`0a069810e`, b13263) takes one RMS over the full hc*n_embd width, as vLLM and SGLang do. 51 goes back to one RMS per
stream by default; `LLAMA_QWEN4_MTP_HNORM_FULL=1` (read once, at load) restores upstream. The norm takes its width from
ne[0] of the weight, so the switch only picks the shape the weight is loaded with. Only the draft head changes.

Why: the search for b13263's lower acceptance (plan item MTPA, 2026-12-16, `~/p100-opt/mtpa/REPORT.md`). 192 fixed
prompts (wikitext, code, chat with and without thinking, 9k-16k long), up to 256 new tokens, on the production line,
greedy and with the production sampling (temperature 1.0, seeded). 95% intervals from a bootstrap over prompts:

| | greedy acceptance | greedy t/s | sampled acceptance | sampled t/s |
|---|---:|---:|---:|---:|
| `p100-b12974` (production) | 0.590 | 72.2 | 0.464 | 62.4 |
| b13263 without 51 | 0.559 | 70.8 | 0.445 | 61.8 |
| b13263 with 51 | 0.578 | 72.4 | 0.458 | 62.9 |

- 51 against b13263 without it: the text is identical on 192/192 prompts in both modes, so this is the draft head alone.
  Acceptance +0.019 [+0.012, +0.029] greedy (+0.013 without the 13 prompts that end in a loop), +0.013 [+0.010, +0.015]
  sampled. Decode +2.5% [+1.6, +3.8] and +1.9% [+1.6, +2.3].
- 51 against production (from the MTPA build, which drafts the same): t/s 1.005 and 1.010, acceptance -0.012
  [-0.026, +0.002] and -0.006 [-0.019, +0.007]. Level, since all four intervals include no change. The rest of the gap
  was not traced. It is largest on raw code at greedy (-0.042 without loops, interval below 0).
- #33702 (`eh_proj` as one matmul) has no effect: acceptance -0.0006 [-0.0016, +0.0004] when undone.
- Not understood: upstream reports better acceptance from #33778, measured on self-fed draft steps on another machine.
  Acceptance per draft position was not recorded here. One quant (UD-Q4_K_M) was tested.

Validation of the patch (krk-lab, `~/p100-opt/p51/`): 0 warnings; test-llama-archs 608 OK, 0 failures, with the switch
off and on; `GDN_PROLOGUE` 10/10. The default equals the MTPA build with #33778 undone and the switch equals b13263
without 51, each on 193/193 requests in both modes (text and draft counts). VRAM peak 15829 MiB per card, as without it.

On a rebase: when upstream touches `nextn.hnorm`, or unsloth replaces the MTP head again, repeat the comparison with
`LLAMA_QWEN4_MTP_HNORM_FULL=1` and drop 51 if upstream's norm accepts as many drafts.

### 52 dflash-sm-tensor-head

`src/llama-model.cpp`, `common/common.cpp`. A DFlash2 draft (DFlash + candidate selector) has no LM head of its own:
it uses the target's `output.weight` through `ctx_other` and runs `ggml_top_k` over the logits in its graph
(`src/models/dflash2.cpp`). Under `-sm tensor` the meta split gives `output.weight` axis 1, so the logits are split by
vocab (2 x 101024 rows for Muse Glimmer) and `GGML_OP_TOP_K`, a per-row op, aborts in `handle_per_row`:
`GGML_ASSERT(src_ss[0].axis != GGML_BACKEND_SPLIT_AXIS_0)`, at load, in the server's `common_context_can_seq_rm`
probe of the draft context. Upstream: issue #27833 (closed as stale), draft PR #27858 (selector on the CPU,
unmerged); master b13743 still aborts. `LLAMA_DFLASH_DEV=0` and `-devd CUDA0` do not avoid it, and `-sm layer` hits
gotcha 54 on this model.

52 mirrors `output.weight` when `LLAMA_SM_TENSOR_MIRROR_OUTPUT` is set to a non-zero value (read once, at load), as
upstream already does for DeepSeek-V4's DSpark draft (`bf0a29cc1`). `common_init_result` sets it before the target
loads when a draft model, a DFlash-family spec type (`draft-dflash`, `-dflash2`, `-dspark`, `-lilicorr`) and
`-sm tensor` are given, and only when the variable is unset, so `=0` turns it off. In router mode each model is
its own process, so only the model with the draft pays for it.

Cost on Muse Glimmer 1.5 30B UD-Q4_K_XL (plan item DFL, `~/p100-opt/dfl/REPORT.md`): +361 MiB per card, decode 39.11
-> 37.84 t/s (-3.2%) without a draft, same text on 8/8 greedy prompts. With unsloth's DFlash2 drafter (Q4_K_M,
n_max 3) decode is 51.8 t/s instead of 39.1, 48.6 instead of 32.9 at 30k depth (README section 3b).

Validation: CPU-only builds of `libllama` / `libllama-common` with 0 warnings, loaded into the production binaries via
`LD_LIBRARY_PATH`; then the production rebuild (8ac874af8): 0 warnings, test-llama-archs 608 OK, 0 failures. Muse
Glimmer without a draft loads with exactly the production memory (12349 MiB per card at 3 x 262144), so the trigger
stays off; the router with the INI loads Qwen4 (`draft-mtp`) unchanged.

On a rebase: drop 52 when upstream handles a vocab-split head in DFlash2 (selector on the CPU or a gather in the meta
backend), and check that `output.weight` still matches `pattern_output_weight`.

### 19b pre-add-float4 (follow-up to 19)

Folded into 19 on b12949 (the no-loop launch of the float4 pre-add sits in 46, the `RMS_NORM_LAUNCH` helper
call in 40; its test struct is `test_add_rms_norm_mul_ext`, next to upstream's own `test_add_rms_norm_mul`
from #31753). What follows describes it as written.

`ggml/src/ggml-cuda/norm.cu` (+45/-34), `tests/test-backend-ops.cpp` (+65). Plan item 19b, written and
measured on 2026-11-12 (`~/p100-opt/19b/REPORT.md` on krk-lab). It was its own commit after 48 until
b12949. It ends the numerical difference that 19 had on b12212 (rebase section) and makes
the fused kernel faster than both the scalar pre-add and stock's pair.

- Kernel: the float4 branch (`do_vec`) of `rms_norm_f32` gets 19's prologue. Each thread loads its
  float4 of `pre_a` and `pre_b` and adds them component by component (the ADD kernel's single float add).
  It writes the sum to `pre_dst` (the residual the next layer reads) and keeps it in `xs[k]`. Upstream's
  sum of squares, block reduction, `rsqrtf` and multiply then run unchanged. A thread reads and writes
  only its own elements, so an in-place ADD is safe. `static_assert(!do_pre_add || !do_vec)` is gone.
- Routing: the pre-add branch of `rms_norm_mul_f32_cuda` calls `rms_norm_f32_dispatch<true, false,
  false, true>` instead of launching the scalar kernel itself. The dispatcher also requires `pre_a`,
  `pre_b` and `pre_dst` to be 16-byte aligned. A pre-add row so gets the block size and `vpt` that stock
  picks for the same RMS_NORM+MUL row (5120 and 5376 wide: `<1024, 4, true>`). Rows the float4 path
  refuses (ncols % 4 != 0, an unaligned operand, more than 16384 columns) keep b12212's scalar pre-add
  launches (`<256>` / `<1024>` with the cache, the same instantiations).
- Grid loop: the float4 1024-thread pre-add runs without the grid-stride loop unless grid y/z were
  clamped or `GGML_CUDA_NORM_GRID_LOOP=1` is set. That gives 40 instead of 48 registers and 6.75 instead
  of 7.00 us, and the loop arm was 0.1-0.3% behind in all six Qwen tests. The other float4
  instantiations loop, as upstream.
- Numerics: on float4 rows the fused launch is bit-identical to stock's ADD followed by the float4
  RMS_NORM+MUL. The SASS of the square sum, reduction, scale and multiply equals stock's kernel. The one
  difference left needs an ADD operand that is not 16-byte aligned while the norm's input is, which only
  a hand-made view produces. Stock's norm goes float4 there and the pre-add falls back to scalar.
- With 19b, Qwen3.8-27B runs no scalar `rms_norm` launch at decode or pp (nsys census). The scalar path,
  and with it 17, 40, 42 and the norm half of 46, only acts on rows the float4 path refuses, or with
  `GGML_CUDA_PRE_ADD_SCALAR=1`.

Checks on krk-lab. base = the b12212 build (CUDA code identical to `fd4af3665`); stock = base with the
four stock-math switches, byte-identical to stock b12212 (2026-11-10). Logits are the
`--kl-divergence-base` files of llama-perplexity on wikitext-2, `-c 2048 -b/-ub 2048`, 20 chunks:

| check | result |
|---|---|
| logits, Q4_K_M F16 | 19b and stock math with three switches: md5 = stock, all 20 chunks equal, ppl 6.0663; `GGML_CUDA_PRE_ADD_SCALAR=1`: differs from stock (2 of 20 chunks equal) and equals base |
| logits, Q6_K q8_0 | 19b: md5 = stock, ppl **6.0940** = stock in every chunk (base and the scalar switch: 6.0782) |
| KLD 19b vs stock | mean -0.000011, the uint16 quantization floor, as for stock against itself; max 0.000004; same top token 100% |
| greedy, 4 prompts (t5 protocol) | 19b = stock = base 4/4; stock math with three switches = stock 4/4 |
| kernel level (norm-shape harness, output and residual hashed) | 19b = stock ADD + float4 RMS_NORM+MUL in every float4 shape, in-place, 2048 rows, clamped grids (66000 and 70000 channels) |
| test-backend-ops | 19709/19709 on CUDA0 and CUDA1 (19680 + 29 new `ADD_RMS_NORM_MUL` cases; those also pass with the scalar switch and with 19 off) |
| test-llama-archs | 3/3 runs, 570/570 |

llama-bench, t/s, median of 10 over two alternated passes (`-sm tensor -fa on`, `-ub 2048` unless listed):

| test | base | 19b | change | 19 off |
|---|---:|---:|---:|---:|
| Qwen Q4_K_M tg128 | 32.88 | 33.30 | +1.27% | 32.89 |
| Qwen Q4_K_M tg128 at depth 16384 | 31.61 | 31.99 | +1.23% | 31.65 |
| Qwen Q6_K q8_0 tg128 | 24.71 | 24.89 | +0.75% | 24.71 |
| Qwen Q4_K_M pp512 (`-ub 512`) | 262.71 | 262.63 | -0.03% | 261.68 |
| Qwen Q4_K_M pp2048 | 470.22 | 470.16 | -0.01% | 467.60 |
| Qwen Q6_K q8_0 pp2048 | 466.71 | 466.89 | +0.04% | 463.86 |
| Gemma 4 31B tg128 | 29.62 | 29.62 | 0.00% | 29.63 |

- Per pre-add at decode: 6.75 us (scalar 9.12; stock's ADD + float4 RMS_NORM+MUL 3.14 + 5.55). At pp2048
  316.5 against 328.1 us. 128 per token per card at decode and 128 per ubatch at pp2048.
- The tg ranges do not overlap; the pp differences are inside the spread. With the scalar switch every
  test equals base (largest difference -0.17%). Turning 19 off now costs tg as well as pp.
- MTP production line (Q6_K, q8_0 KV, `--load-mode dio`, 4 requests, runs ordered 19b/base/base/19b):
  same texts and acceptance, +0.65% t/s (43.54 -> 43.82, 48.86 -> 49.18, 55.08 -> 55.44), 15791 MiB per
  card in both.

Switch (read once): `GGML_CUDA_PRE_ADD_SCALAR=1` restores b12212's scalar pre-add (logits md5, ppl,
greedy and bench equal base). `GGML_CUDA_DISABLE_FUSE_PRE_ADD=1` still turns 19 off. Stock math for
greedy comparisons now needs three switches (test checklist).

### Meta backend gist

Only used with `-sm tensor` (`ggml/src/ggml-backend-meta.cpp`). Replaces the buffer-global
rotating `stc_compute[2]` shard containers with containers owned by the backend instance
that runs the graph, plus identity-validated scratch pools for graph-external `set/get_tensor`.
Fixes `GGML_ASSERT(bcj.nodes[i]) failed` in `ggml_backend_meta_graph_compute` after a graph
rebuild. Applied as commit `p100: meta backend graph reuse fix`.

Crash signature on stock upstream (b10133 through b10615, `ggml-backend-meta.cpp:1836`):
fires on the first decode of a request with a near-exact prefix cache hit (`sim_best`
0.997-1.000) over a large context, before any prompt-processing line is logged. Not a size
threshold: crashed at 48.9k / 63.2k / 65.6k tokens while 42k, 43k and 62k went through, and
high similarity alone is not sufficient either. The child aborts, the router respawns it and
the next request reprocesses the whole conversation (minutes at ~280 t/s pp) - that
reprocessing is the visible symptom. Noise in the same log, not causes:
`llama_params_fit is not implemented for SPLIT_MODE_TENSOR`, the NCCL `libnccl-*.so`
plugin-not-found lines, the Qwen-VL image-token warning.

With the gist the equivalent assert is the `GGML_ASSERT(bcj.nodes[i])` right after
`ggml_backend_meta_simple_tensor_ensure(backend_ctx->stc_compute[...], node, j)`. If it ever
fires again, `LLAMA_GRAPH_REUSE_DISABLE=1` is the escape hatch (see knobs; -27% tg here).

Validated 2026-08-26 on the same workload: single instance to 89,139 tokens,
`graphs reused = 39203`, no assert; passed every old crash point and dozens of
`f_sim_best = 1.000` / 0.998-0.999 requests at 65.8k-87.5k. Both cards at 15,472 MiB from
one PID, nothing on CPU (no partial-offload regression).

Adaptations made against b10630:

- Upstream #27574 changed the PARTIAL-split branch of `ggml_backend_meta_buffer_set_tensor`
  (contributor mask). Upstream's logic is kept, only the shard lookup is swapped for
  `scratch.get(tensor, j)`.
- `ggml_backend_meta_buffer_memset_tensor` was added upstream after the gist and still used the
  static-only lookup, which returns `nullptr` for compute tensors and views under the gist's
  design. It now uses a scratch pool like set/get_tensor.
- `ggml_backend_meta_buffer_init_tensor` is a no-op with the gist, but upstream #27586's
  `ggml_backend_buffer_init_tensor(simple_buf, t_ij)` inside `init_tensor_impl` is kept, so
  simple backends still see init for every shard that gets registered.
- Dead code after the merge removed: `params_compute`/`compute_headroom` in
  `ggml_backend_meta_alloc_ctx_tensors_from_buft`, `params` in `..._buffer_type_alloc_buffer`,
  `#include <set>`.

Upstream did not touch `ggml-backend-meta.cpp` between b10630 and b81c99b47; the gist commit
re-applied without conflict. On b11436 one conflict: #23671 renamed
`ggml_backend_meta_alloc_ctx_tensors_from_buft` to `ggml_backend_meta_buffer_type_alloc_buffer_n`,
gist side kept. Patch 45 fixes a scratch-pool bug in the gist itself.

When rebasing, any new function in `ggml-backend-meta.cpp` that calls
`ggml_backend_meta_buffer_simple_tensor()` on non-static tensors needs the same treatment.
`grep -n "ggml_backend_meta_buffer_simple_tensor(" ggml/src/ggml-backend-meta.cpp` should
list only its definition and the call inside `ggml_backend_meta_simple_tensor_ensure`.

## Runtime knobs added by the patches

| Variable | Patch | Effect |
|---|---|---|
| `GGML_CUDA_DISABLE_FUSE_CPY`, `GGML_CUDA_DISABLE_FUSE_L2_NORM` | 18 | kill switches |
| `GGML_CUDA_FUSE_LOG=1|2` | 18 | log which fusion rules fired / why not |
| `GGML_CUDA_DISABLE_FUSE_PRE_ADD` | 19 | kill switch |
| `GGML_CUDA_PRE_ADD_SCALAR=1` | 19 (from 19b) | kill switch for the float4 pre-add (19's pre-add back on the scalar kernel of b12212: its summation order, not bit-identical to stock) |
| `GGML_CUDA_DISABLE_FUSE_ADD_UNARY_MUL` | 20 | kill switch |
| `GGML_CUDA_DISABLE_CPY_ROWS` | 26 | kill switch |
| `GGML_CUDA_DISABLE_CONCAT_ROWS` | 27 | kill switch (`GGML_CUDA_DISABLE_FUSE_CONCAT_GATHER` went with 27's fold on b12949) |
| `GGML_CUDA_DISABLE_TOP_K_PARTIAL` | 28 | kill switch (not on the branch) |
| `LLAMA_SAMPLER_PREFILTER=0` | 13, 43 | kill switch (43 has none of its own) |
| `LLAMA_DEC_SLOTS=N` (default 4, 0 = off), `LLAMA_DEC_MAX_TOK` (default 4) | 22 | decode slots (not on the branch) |
| `LLAMA_MTP_DRAFT_VOCAB=<file>` | 15 | enable draft vocab subset |
| `GGML_A16_*` | 12 | Q4_1 HFMA2 kernel tuning |
| `GGML_META_SCRATCH_SRC=1` | 49 | kill switch (the gist's scratch pools register the whole src graph of a tensor again; Qwen4-35B-A3B with MTP on `-sm tensor` then aborts at request 1) |
| `GGML_CUDA_DISABLE_FUSION=1` | upstream | disables all CUDA fusion, including the patched rules of 18, 19, 20, 23 (since #33087 the check sits in the callers of `ggml_cuda_try_fuse`) |
| `LLAMA_GRAPH_REUSE_DISABLE=1` | upstream | disables graph reuse (28.9 -> 18.1 t/s tg here, -27%; pp unchanged) |
| `LLAMA_SERVER_CKPT_LEGACY=1` | 31 | upstream checkpoint placement (3 checkpoints + 3 decodes per follow-up) |
| `GGML_CUDA_DISABLE_MMVQ_F16_K=1` | 32, 33 | kill switch (HFMA2 K-quant matvec: Q4_K, Q5_K, IQ4_XS, Q6_K; back to the int8 path) |
| `GGML_CUDA_DISABLE_MMVQ_F16_K_TYPES=q5_K,iq4_xs,...` | 33 | per-type kill switch (comma separated `ggml_type_name` values) |
| `GGML_A16K_*` | 32, 33 | HFMA2 K-quant kernel tuning (`ROWS`, `NWARPS`, `PF`, `SMALL_GRID`, `NCOLS_MIN/MAX`, `LOG`); `NCOLS_MIN` overrides the per-type minimum (IQ4_XS default 4) |
| `GGML_A16K_SHORTK=0` | 34 | kill switch (prefetch mode 2 off, patch 33 configuration) |
| `GGML_A16K_SHORTK_NB=N` (default 24), `GGML_A16K_PF=2` | 34 | width-1 block-count threshold for mode 2; force prefetch mode 2 |
| `GGML_CUDA_MMVQ_MAX_COLS_SM60=8` | 35 | kill switch (per-type MMVQ column ceiling on GP100; 8 or 0 = upstream `ne11 <= 8`, values below 8 clamped) |
| `GGML_CUDA_MMVF_PASCAL_LEGACY=1` | 50 (for 05) | kill switch for 05 (F32 `mmvf` up to 3 columns on Pascal, as upstream; 4-8 go to cuBLAS again). Part of the stock-math set since 2026-12-04 |
| `LLAMA_QWEN4_MTP_HNORM_FULL=1` | 51 | kill switch (Qwen4's MTP hidden norm over the full hc*n_embd width, as upstream since #33778). Changes the drafts, not the text: set it to compare draft acceptance with stock |
| `LLAMA_SM_TENSOR_MIRROR_OUTPUT=0|1` | 52 | 1 = `output.weight` mirrored on every device under `-sm tensor` (DFlash2 drafts need it); common sets 1 when a DFlash-family draft runs with `-sm tensor` and the variable is unset, 0 = kill switch |
| `GGML_CUDA_MMVQ_COLS_CHUNK=N` (2-8, default 7), `GGML_CUDA_MMVQ_COLS_LOG=1` | 35 | target chunk width of the column split (floor N-1; 8 = fewest chunks); log the first 32 chunked calls |
| `GGML_CUDA_FATTN_TILE_LEGACY=1` | 36 | kill switch (b10758 flash-attention tile kernels: old `(256, 256, 2)` entry, no GQA 6 packing) |
| `GGML_CUDA_FATTN_LOG=1` | 36 | one stderr line per distinct flash-attention launch tuple (kernel kind, ncols1/ncols2, config, blocks per SM, parallel_blocks, grid) |
| `LLAMA_SERVER_CKPT_SAVE_LEGACY=1` | 37 | kill switch (a freshly allocated buffer for every context checkpoint) |
| `GGML_CUDA_FATTN_PB_TIEBREAK=0` | 38 | kill switch (b10758 `parallel_blocks` search; `GGML_CUDA_FATTN_TILE_LEGACY=1` implies it) |
| `GGML_CUDA_FATTN_GQA6_MIN_KV=<n>` | 38 | smallest n_kv for the GQA 6 packing: default 2560 (7680 at 2 Q columns), 16384 = patch 36, 0 = always, also with one kv head |
| `GGML_CUDA_DISABLE_DEQUANT_VEC=1` | 39 | kill switch (Q4_K and IQ4_XS dequant back to per-element stores and one super block per CUDA block) |
| `GGML_CUDA_NORM_CACHE_LEGACY=1` | 40, 42 | kill switch (`rms_norm_f32` register cache limited to 4 values per thread, `ncols <= 4096`, as in patch 17). Since b12212 it only affects the scalar path: rows the #29720 float4 path refuses (ncols % 4 != 0, unaligned, mul/add broadcast along the row), and since 19b 19's pre-add only on such rows or with `GGML_CUDA_PRE_ADD_SCALAR=1` |
| `GGML_A16K_CHECK=1` | 41 | debug: sync after every HFMA2 K-quant launch and print the first 8 calls with a non-finite dst (tensor, type, shape, block count, first bad value, non-finite count of src1, per-block amax stats) |
| `GGML_CUDA_CUBLAS_CHUNK_MB=N` (default 256, 0 = off) | 44 | kill switch and threshold: a converted src0 copy above N MiB is converted and multiplied in row chunks of N MiB; 0 restores the single whole-matrix copy. Values below the largest ffn weight cost pp (64 MiB -3.3%, 32 MiB -10.9% on pp2048) |
| `GGML_CUDA_CUBLAS_CHUNK_ROWS=N`, `GGML_CUDA_CUBLAS_CHUNK_LOG=1` | 44 | test knobs: force N rows per chunk whatever the size of src0 (N=1 makes cuBLAS pick another kernel and moves results past the test tolerance); one stderr line per split call |
| `GGML_CUDA_NORM_GRID_LOOP=1` | 46 | kill switch for the norm part (upstream's channel/sample grid-stride loop in every scalar 1024-thread `rms_norm_f32` launch and, since 19b, in the float4 1024-thread pre-add; the other float4 kernels of #29720 always loop, as upstream) |
| `GGML_CUDA_GDN_COLS_PER_WARP=1|4` | 46 | GDN state columns per warp for every launch; unset = 1 on pre-Volta at `n_tokens <= 2` without a replay (b12212: `n_tokens <= 8`), else 4 (upstream). 4 = kill switch and the stock reduction order |
| `LLAMA_STATE_PREFAULT=0|1|2` | 47, 48 | prefault of grown state buffers: 0 = none (upstream since #30137), 1 = memset (patch 47), 2 = `MADV_POPULATE_WRITE` (default since 48) |
| `LLAMA_STATE_THP=0|1|2` | 48 | state buffers of 32 MiB or more: 0 = `std::allocator` (kill switch; with `LLAMA_STATE_PREFAULT=1` = patch 47), 1 = 2 MiB-aligned mapping, `MADV_HUGEPAGE` while `/proc/buddyinfo` has free 2 MiB blocks (default), 2 = without that guard (measurement only: compaction stalls) |

No kill switch: 01, 02, 10, 11, 14, 16, 17, 21, 29, 30, 45 (and the MoE-only 07).
To bisect one of those, build with the commit dropped (`git rebase -i` or
`git revert`). 21 is a scheduler patch (`ggml-backend.cpp`, lazy `ggml_backend_sched_reset`)
next to where the meta backend crash lived; it was on the branch for the 89k validation run
above, so it is cleared for `-sm tensor`, but it is the first one to drop if scheduler-side
symptoms come back.

Graph reuse is a CPU-side optimization (skips graph rebuild and the meta backend's re-split
across devices); it has nothing to do with KV/prompt caching, which is `cache_prompt` plus
LCP slot matching in the server.

## Runtime notes (2x P100, `-sm tensor`)

- FIXED by patch 41 (2026-09-07, plan items C6 and B4d): on Gemma 4 31B (UD-Q4_K_XL) patches 32/33
  produced nan logits at matvec widths, a half range overflow in the Q6_K epilogue (IQ4_XS had the same
  defect latent). With 41 the chat output is byte-identical to stock and tg is 1.63x stock. Every model
  that is new to the branch gets a run with `GGML_A16K_CHECK=1` and a chat greedy sample before it is
  served (plan gotcha 31).
- Quantized KV under `-sm tensor` works on this branch (upstream #23792; the gist and patch 45 do not
  break it). Validated 2026-10-15 with Qwen3.8-27B UD-Q6_K, `-ctk/-ctv q8_0`, `-c 145000`, MTP width 3
  (plan item C9): 139k-token fill and prefix-hit follow-ups clean, greedy byte-identical to stock with
  `GGML_CUDA_DISABLE_MMVQ_F16_K=1 GGML_CUDA_FATTN_TILE_LEGACY=1`, perplexity equal to stock. Widths 1-2
  run upstream's VEC on q8_0 directly; width 3+ converts K/V to F16 (upstream) and then runs the TILE
  kernel that patches 36/38 retune.

## Rejected after measurement, no patch number (plan rule 0.2)

Both are written up in P100-OPTIMIZATION-PLAN.md (Tier 1 rows, gotchas 37-40, What not to do) and kept as
uncommitted diffs plus reports on the server so nobody rebuilds them from scratch.

- E7 (2026-09-09, `~/p100-opt/e7/`): multi-block `rms_norm_f32` for the single-row tg case with a redundant,
  bit-exact reduction. The patch 19 pre-add form writes into one of its own inputs (in-place ADD), so several
  blocks per row race; where it applies, redundant reads make the launch 1.22x slower. Any multi-block norm
  needs a disjoint two-phase split, which costs a launch and bit-exactness.
- E8 (2026-09-09, `~/p100-opt/e8/`): the GLU / gated-MUL kernel writes the following matvec's a16k or q8_1
  activation into the patch 10/32 single-slot caches, so the matvec's quantize launch is skipped (335 -> 207
  per token per card, bit-exact, self-checked). Qwen tg +0.4-0.55%, Gemma 4 -0.4% because its a16k layout 2
  halves the transaction size of the fused elementwise part; rejected as too little for 680 lines in
  `mmvq.cu`, `mmvq-k-f16-sm60.cu`, `unary.cu`, `quantize.cu`, `ggml-cuda.cu`.

## Updating to a new upstream

The branch is a linear commit series, so updating is one rebase:

```sh
git fetch origin --tags
git branch p100-b<new-build> p100-b<old-build>             # old branch stays untouched
git rebase --onto <new-tag> <old-base> p100-b<new-build>   # old-base: the "Base:" commit above
git range-diff <old-base>..p100-b<old-build> <new-tag>..p100-b<new-build>   # '=' except resolved patches
```

`git fetch origin` over HTTPS fails on the workstation (`could not read Username for
'https://github.com'`, git 2.34, sandboxed or not) while SSH works, so fetch upstream with:

```sh
git fetch git@github.com:ggml-org/llama.cpp.git \
    '+refs/heads/master:refs/remotes/origin/master' 'refs/tags/*:refs/tags/*'
```

Turn on `git rerere` once (`git config rerere.enabled true`) so a conflict resolved once is
replayed automatically on later rebases.

For each conflicting commit decide:

1. **Fixed or superseded upstream** - drop the commit (`git rebase --skip`), remove its row
   above and say so here.
2. **Moved** - resolve, keep the commit, note anything non-obvious in the patch section above.
3. **Rewritten upstream** (like 09) - reimplement on the new structure or drop.

Folding a follow-up into its patch (done for 19b on b12949): after the plain rebase, a second
`git rebase -i` with `GIT_SEQUENCE_EDITOR` set to a sed script (there is no interactive editor in the
agent sessions) that moves the follow-up right after its patch as `fixup`, plus an `exec git commit --amend`
for the message. Hunks of the follow-up that extend code a later commit introduces move into that commit.
`git diff <tip before the fold> <tip after>` must be empty, and every commit of the group must still
compile on its own.

Since #33087 (b12949) the CUDA fusion rules live in `ggml/src/ggml-cuda/fusion.cu`. A patch hunk that
merges clean into what is left of `ggml-cuda.cu` can be dead code: grep both files for every patched rule
after a rebase.

A clean merge can still be wrong when new upstream code uses a name that a patch changed. On b13263
upstream's GDN prologue launch used the file constant `gdn_cols_per_warp` inside the launcher that 46 templates
on `cols_per_warp` (rebase section). The production lines (`-sm tensor`) never ran that kernel; only the full
test-backend-ops did. So run the full suite on the GPUs every time, not only the production lines.

Then update the "Base:" line and the status table, and run the test checklist. Also check
whether upstream retuned values a patch overrides (02, 05, 07, 08 change constants that
upstream tunes for newer hardware).

To regenerate patch files in the layout of the source repo:

```sh
git format-patch --no-numbered --zero-commit -o patches/ <base>..p100-b<build>
```

## Test checklist (on the GPU server)

```sh
cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=60 -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
./build/bin/test-backend-ops                       # b13263: 23694 tests per card, 0 failures (b12974: 22495)
./build/bin/test-llama-archs                       # every arch through -sm tensor on the GPUs (meta backend); b13263: 608 cases (b12974: 604, qwen4exp included)
./build/bin/llama-bench -m <model> -ngl 99 -sm tensor -p 512 -n 64   # compare with stock master
~/p100-opt/c2/check6.sh                            # GQA 6 tile path of 36/38 (no test-backend-ops case)
```

`test-llama-archs` is the only test that exercises `ggml-backend-meta.cpp`; it skips the meta
configuration on CPU-only machines, so it has to run on the server. Run it several times: the
scratch-pool bug that patch 45 fixes crashed only 1 run in 4 (b10758) to 4 in 15 (b11436).

If `test-backend-ops` reports a single MUL_MAT failure, rerun the full unfiltered suite two
or three times rather than the filtered single case: the `-p` filter changes the random
draw, so "passes alone" only says the case is data dependent, not that it is harmless.
Reproducible in the full run but not alone = unlucky draw; intermittent in the full run =
something real.

Then the real workload: `llama-server` with the usual flags. The shape that used to crash
is a large context (50k+) followed by a request with a near-exact prefix cache hit
(`sim_best` 0.997-1.000 in the log), i.e. a long chat that keeps going. Watch for the
assert and for the router respawning the child; `GGML_META_DEBUG=1` logs the meta backend's
rebuilds if that needs pinning down.

Output vs. stock: the patches that change numbers are 05 (F32 matmuls of 4-8 columns on Pascal: mmvf where
stock runs cuBLAS; on Qwen4-35B-A3B the MoE router at MTP verify and the server's 4-token prompt tail), 12 (Q4_1 weights, n >= 2), 15 (off
unless `LLAMA_MTP_DRAFT_VOCAB` is set), 19 (on b12212 only until 19b: the pre-add norms kept the scalar
summation order where stock's ADD + RMS_NORM+MUL runs #29720's float4 path; bit-identical since 19b, which
is part of 19 since b12949), 32/33 (every Q4_K, Q5_K,
Q6_K matvec at decode widths 1-8, on by default), 35 (every quantized MUL_MAT from 9 columns up to the per-type
ceiling of 32-64: short prompts, the server's first prompt batch of n-4 tokens, follow-up re-decodes; chunked
MMVQ where stock dequantizes for cuBLAS), 36 (flash-attention summation order on long
prompts, seen on b11436 after ~75 tokens of a 22k-token prompt; on b11682 the branch defaults equal
stock on that prompt) and 46 (GDN reduction order at 1-2 tokens without a replay on Pascal; 1-8 tokens up to b12212). Run the greedy comparison
(`--temp 0 --seed 1`, same prompt, this build vs a stock build of the same base commit) with
`GGML_CUDA_DISABLE_MMVQ_F16_K=1 GGML_CUDA_FATTN_TILE_LEGACY=1 GGML_CUDA_GDN_COLS_PER_WARP=4
GGML_CUDA_MMVQ_MAX_COLS_SM60=8 GGML_CUDA_MMVF_PASCAL_LEGACY=1`. The third switch dates from patch 46. The fourth dates
from 2026-12-04 (SW3S): the earlier checks never contained a batch of 9-64 tokens, while the server's MTP smoke did. The
fifth (patch 50) dates from the Qwen4 bring-up the same day: on Qwen3.8 four switches already reproduced stock, on
Qwen4-35B-A3B they did not (request 0 differed at byte 315) and five do (all 7 requests). From b12212 until 19b the
set also needed `GGML_CUDA_DISABLE_FUSE_PRE_ADD=1`. For server runs with follow-up requests (a chat
continued from a restored checkpoint) add `LLAMA_SERVER_CKPT_LEGACY=1`: patch 31 decodes the follow-up as
one batch where upstream decodes several, which can change a near-tied token (b13263: request 3 of g2client).
To compare the draft acceptance of Qwen4 as well, add `LLAMA_QWEN4_MTP_HNORM_FULL=1` (patch 51 changes the drafts,
not the text).
Stock `test-backend-ops -o MUL_MAT` aborts on sm_60 since b13263, also with the switches (rebase section). With the switches
set the output is expected to be identical to the last token, not just similar, and any
divergence is a bug; bisect at runtime with the kill switches above (start with `GGML_CUDA_DISABLE_FUSION=1` on both builds,
since it turns off stock's fusions too, then `LLAMA_SAMPLER_PREFILTER=0`) before rebuilding anything. Without the switch the Q4_K path
of 32 may take a different token at a near-tied position (2026-09-03: identical for the first
76 words of a 256-token run, then a different continuation); its check is the perplexity one
in the section on 32.

Since the 2026-09-02 rebase upstream forces the fused GDN ops on (#27877 set `auto_fgdn = false`,
`fused_gdn_ar/ch = true`); b10630 probed the backend first. With CUDA and the meta backend the
probe should already have picked fused, so no change is expected for `qwen35`. A tg difference
on `qwen35` that the kill switches above do not explain points here first.

## Change log

- 2026-08-26: branch created on `b10630`. Patches 01-08, 10-21, 23-30 applied via rebase from
  `b10133` (28 without conflict). 09 not applied (upstream rewrite), 22 pending (trivial
  conflict). 13 needed a source fix (`has_logit_bias` removed upstream). Host-side patches
  (11, 13, 15, 21) compile-checked with a CPU-only build and `test-sampling`; CUDA build not
  yet verified.
- 2026-08-26: step 2, philpax meta backend gist applied (1 conflict hunk, memset_tensor
  adapted, dead code removed). `ggml-base` compiles clean; not yet run on the GPUs.
- 2026-08-26: first server run (2x P100, CUDA 12.6, NCCL): CUDA build OK, `test-llama-archs`
  all OK including `qwen35` on Meta, `test-backend-ops` 13567/13568. The one failure,
  `MUL_MAT(type_a=q4_1,type_b=f32,m=16,n=1,k=32,...)`, passes when rerun alone on either GPU
  (`-o MUL_MAT -p 'type_a=q4_1,type_b=f32,m=16,n=1,k=32'`). No patch is Q4_1-specific on the
  n=1 path (12 needs n >= 2), so this is taken as the fp16 `m*s` term of upstream's Q4_1
  vec_dot on sm_60 going borderline for an unlucky random draw at one block of K. Not a real
  inference shape; treat a recurrence as known unless it becomes deterministic.
- 2026-08-26: crash test on the server (Qwen3.8-27B Q4_K_M, `-sm tensor -fa on -c 200000
  -b 2048 -ub 2048 -np 1`, router mode). Stock upstream crashed at 48.9k / 63.2k / 65.6k
  tokens on prefix-cache-hit decodes; this branch ran one instance to 89,139 tokens with
  39,203 graph reuses and no assert. pp 475 t/s at 3.7k -> ~270 t/s at 89k, tg 28.9 -> 22.8
  t/s (normal attention scaling). `LLAMA_GRAPH_REUSE_DISABLE=1`: tg 18.1 t/s flat, pp
  unchanged. VRAM is preallocated at load (~94% per card), no headroom for more context or a
  second slot. Conclusion: the fault was upstream's meta backend, not the patch set; the
  gist is what fixed it (a plain version bump would not have - the only meta-backend commits
  between b10133 and b10615 are #26502 and its revert #27433, plus #27574 which is a
  different mechanism).
- 2026-09-02: rebased onto `b81c99b47` (`b10758` + 1; 128 upstream commits, 2026-08-26 to
  2026-09-02). 03 and 06 dropped (superseded by #27621 and #26264), 28 deferred (`top-k.cu`
  rewritten by #27466). 23 and 24 conflicted with #25952 at the top of `ggml_cuda_try_fuse`,
  both rules kept; 25 and 27 only conflicted in a dry run that had skipped 23. The gist and every
  other patch applied without conflict. Upstream did not retune the constants of 02, 05, 07, 08
  (its mmvq/mmvf changes are SWIGLU_CLAMP fusion plumbing) and did not touch
  `ggml-backend-meta.cpp`. Old tip kept as branch `p100-b10630`. Host side compile-checked with
  the CPU-only build (`llama`, `llama-common`, `test-sampling` build and `test-sampling` passes;
  the full `build-cpu` target set now fails on upstream's `test-chat` including server headers
  that need `mtmd.h` with `LLAMA_BUILD_TOOLS=OFF`, unrelated to the patches). CUDA build and the
  test checklist not yet run on the server. The patch repo moved to a `v0.2.0` base on 2026-08-29
  (`dc4740d`); `v0.2.0` predates b10630, so its patch files are not newer than this branch.
- 2026-09-03: Tier 0 of `P100-OPTIMIZATION-PLAN.md` measured on the server (hardware fact sheet,
  baselines branch vs stock, nsys breakdowns, NCCL transport, server per-request timeline). First
  local patch `p100x: 31-server-ckpt-adopt` (follow-up prompt phase 1302 -> 732 ms).
- 2026-09-02: branch `p100` renamed to `p100-b10758`; one branch per upstream base from now on
  (see Branch layout). The fork's `p100` (`e9b087580`) is two doc commits behind `p100-b10630`.
- 2026-09-03: local patch 32 (`p100x: 32-mmvq-q4k-hfma2`): HFMA2 Q4_K matvec for sm_60, widths
  1-8, 1.49x-2.85x the int8 path per call, tg +2.5% on the mixed UD-Q4_K_M (Q4_K is 17.7% of its
  tg kernel time; Q5_K/IQ4_XS/Q6_K next). Perplexity at `-ub 1`/`-ub 8` within 0.13% of stock (the int8 path equals stock); greedy
  identical to stock with the kill switch, diverges after 76 words without it. Full `test-backend-ops`
  14675/14675 on CUDA1 and 14674/14675 on CUDA0 (the known q4_1 width-1 tolerance case, passes
  alone and on stock). Kill switch `GGML_CUDA_DISABLE_MMVQ_F16_K=1`.
- 2026-09-04: local patch 33 (`p100x: 33-mmvq-k-hfma2`): the HFMA2 matvec of 32 generalized to
  Q5_K, IQ4_XS (widths 4-8 only, its int8 path already runs at 400 GB/s) and Q6_K; files renamed to
  `mmvq-k-f16-sm60.cu/.cuh`. tg 30.0 -> 31.6 t/s at d0 (+5.2%; +7.8% over the int8 path), 28.8 ->
  30.3 at d16384. Full `test-backend-ops` 14675/14675 on both cards; perplexity within 0.25% of stock
  at `-ub 1`/`-ub 8` (the int8 path equals stock); greedy identical to stock with the kill switch.
  New per-type kill switch `GGML_CUDA_DISABLE_MMVQ_F16_K_TYPES`.
- 2026-09-04: local patch 34 (`p100x: 34-mmvq-k-shortk`): prefetch mode 2 (header loaded in its own
  step) per type and width in the HFMA2 K-quant matvec, chosen with a new any-shape timing tool; tg
  +0.5% (31.7 t/s at d0, +8.2% over the int8 path), speculative verify widths 2/4 +4% / +2%; no math
  change (greedy byte-identical to the switch-off path); full `test-backend-ops` 14675/14675 on both
  cards. Kill switch `GGML_A16K_SHORTK=0`. The short-k gap itself stands (0.74-0.81 of the long-k rate)
  and a shorter warp step is measured out (-18-26%).
- 2026-09-05: local patch 35 (`p100x: 35-mmvq-cols-sm60`): MMVQ column-chunk loop for 9-64 columns on
  GP100 (dispatch only, no kernel change): balanced chunks of about 7 columns over the activations
  quantized once, per-type ceiling Q4_K 64, Q5_K 48, Q6_K 32, IQ4_XS 64, int8 32, above which dequant +
  cuBLAS stays. pp9 3.87x, pp16 2.84x, pp28 2.30x, pp32 1.93x, pp48 1.43x, pp64 1.12x, unchanged at 96+;
  the 25k-chat follow-up prompt phase 710 -> 434 ms (request 1.34 -> 1.07 s); tg and pp2048 unchanged.
  Perplexity within 0.36% of stock at `-ub 16/32/64`; greedy byte-identical new vs old; full
  `test-backend-ops` 14675/14675 on both cards. Kill switch `GGML_CUDA_MMVQ_MAX_COLS_SM60=8`.
- 2026-09-06: local patch 36 (`p100x: 36-fattn-tile-p100`, measured 2026-09-05): Pascal FP16
  flash-attention tile table for D=256 (the model is D=256 GQA 6, not D=128): the tg entry had no
  register budget (255 registers, 8 warps per SM) and GQA 6 fell onto `ncols2 = 2` with a 3x K/V
  re-read; `(128, 4, 64, 64)` for `ncols 2` plus `ncols2 = 6` packing above n_kv 16384 at 1-2 Q
  columns. Attention kernel 1.31x at 32k, 1.70x at 128k; tg +0.7% at d0, +1.6% at d16384, +3.3% at
  d32768, +7.9% at d65536; pp unchanged (its entry is already optimal). Full `test-backend-ops`
  14675/14675 on both cards plus `c2/check6.sh` for the GQA 6 path (the suite has no such case);
  perplexity identical to stock; greedy byte-identical after a 22k prompt. C3 (VEC at tg) and C4
  (forced `parallel_blocks`) measured out. Kill switch `GGML_CUDA_FATTN_TILE_LEGACY=1`.
- 2026-09-06: local patch 37 (`p100x: 37-server-ckpt-save`): recycle the storage of an erased context
  checkpoint instead of allocating a fresh 149.6 MiB vector per save; checkpoint save 112.4 -> 96.4 ms,
  follow-up prompt phase 433.3 -> 416.9 ms (-3.8%), RSS unchanged, checkpoints byte-identical (17/17
  against a second save of the same state). The plan's premise was wrong: the DtoH copy is 30.5 ms at
  5.14 GB/s (faster than the 36.9 ms restore); the rest of the old window was the allocation, which was
  hiding ~66 ms of decode in flight. Kill switch `LLAMA_SERVER_CKPT_SAVE_LEGACY=1`.
- 2026-09-06: local patch 38 (`p100x: 38-fattn-pb-tiebreak`): `parallel_blocks` tie-break in `launch_fattn`
  (smallest value with the same number of KV rounds; one Q column, Pascal only) and the GQA 6 packing gate
  of 36 lowered from n_kv 16384 to 2560 (7680 at 2 Q columns), now the knob `GGML_CUDA_FATTN_GQA6_MIN_KV`.
  Per launch 1.10-1.21x from n_kv 2560 to 12288 against 36, 1.18x at 8192 from the tie-break alone; model
  tg unchanged within 0.3% (about 16 FA launches per token). FA suite 2942/2942 in all arms, full suite
  clean on CUDA1 and one unrelated flaky iq1_s case on CUDA0; check6 22 shapes; perplexity identical;
  greedy byte-identical to stock with the packed kernel running. Kill switches
  `GGML_CUDA_FATTN_PB_TIEBREAK=0`, `GGML_CUDA_FATTN_TILE_LEGACY=1`.
- 2026-09-07: local patch 39 (`p100x: 39-convert-vec`): the contiguous F16/BF16 <-> F32 conversion around
  every cuBLAS call moves 4 elements per thread in 8-byte transfers (`convert_unary` 165 -> 520 GB/s, 29% -> 93%
  of the copy ceiling), and the Q4_K / IQ4_XS dequant-to-F16 kernels store each contiguous group of 4 as one
  8-byte transfer with 8 super blocks per block (q4_K 168 -> 461 GB/s, iq4_xs 212 -> 330). pp2048 420.8 -> 449.4
  t/s at `-ub 2048` (+6.8%; conversion +5.55%, dequant +1.22%), 235.1 -> 248.3 at `-ub 512` (+5.6%); tg unchanged.
  Output byte-identical: perplexity 5.4367 in every arm including stock, greedy identical, full suite
  14675/14675 on both cards. The plan's A2 premise was wrong: block packing alone is a no-op, these kernels are
  store bound. Kill switches `GGML_CUDA_DISABLE_CONVERT_VEC=1`, `GGML_CUDA_DISABLE_DEQUANT_VEC=1`.
- 2026-09-07: local patch 40 (`p100x: 40-norm-cache-5120`): the `rms_norm_f32` register cache of patch 17 now
  covers rows up to 5*1024 columns (`max_cache` is a template parameter, default 5), so Qwen3.8-27B's 5120-wide
  norms stop reading the row twice: 6.33 -> 3.89 us per run at 5120x1 in test-backend-ops perf, 10.2 -> 8.8 us
  per launch in the model (129 per token per card); tg 31.91 -> 32.11 t/s at d0 (+0.6%), 30.91 -> 31.10 at
  d16384, pp unchanged; registers unchanged, no spills; output byte-identical, perplexity identical. Kill switch
  `GGML_CUDA_NORM_CACHE_LEGACY=1`.
- 2026-09-07: C6 Gemma 4 31B measurement pass (no patch): `-sm tensor` accepts gemma4 (deny-list); no
  flash-attention regression on 11 launch shapes, the patch 38 tie-break gains 1.094x on the D=512 GQA 8
  launch at n_kv 4096; tg 17.5 -> 28.8 t/s at d0 vs stock (1.645x), pp2048 362 -> 385 (1.063x). Found the
  nan of patches 32/33 on this model (see Runtime notes); patch 40's cache does not fire at n_embd 5376.
- 2026-09-07: local patch 41 (`p100x: 41-mmvq-k-f16-range`): the Q6_K and IQ4_XS epilogues of the HFMA2
  K-quant matvec take the sub-block scale times 1/8 and d times 8 (both exact, product unchanged) so the
  half intermediates stay inside range; the old 4-bit bound let Q6_K reach 2^18 and overflow to inf on
  Gemma 4 31B (layer 44 attn_v first, nan logits at every matvec width). Gemma chat byte-identical to
  stock, tg 1.63x stock (-0.46% vs the broken build); Qwen byte-identical, tg -0.08%; full suite
  14675/14675 on both cards. Debug knob `GGML_A16K_CHECK=1`.
- 2026-09-07: local patch 42 (`p100x: 42-norm-cache-5376`): `rms_norm_f32` register cache limit 5 -> 6 values
  per thread so rows up to 6144 columns are cached; Gemma 4 31B (n_embd 5376) tg64 28.63 -> 29.08 t/s (+1.6%),
  Qwen unchanged, registers 30-32, no spills, output byte-identical.
- 2026-09-07: local patch 43 (`p100x: 43-sampler-prefilter-grammar`): the patch 13 prefilter now runs
  with a grammar in the chain unless `grammar_first` is set (rejection sampling already rebuilds the
  vocabulary on a reject, so the token is the same); a request with `tools`, the coding-harness shape,
  had 0 of 512 samples prefiltered and gains 1.47% tg (31.44 -> 30.98 ms per token; the prefilter is
  worth 1.45% on plain chat and 3.4% under MTP); replies and tool calls byte-identical, no grammar
  rejection observed. No new switch (`LLAMA_SAMPLER_PREFILTER=0`).
- 2026-09-08: local patch 44 (`p100x: 44-cublas-src0-chunk`): the compute-type copy of a huge src0 is
  converted and multiplied in 256 MiB row chunks (the M dimension of the GEMM), one buffer reused, so the
  VMM pool no longer has to hold the whole F16 LM head. Pool high-water at a wide verify batch 1280 -> 324
  MiB per card on Qwen3.8-27B and 2774 -> 342 on Gemma 4 31B; the `cuMemCreate: out of memory` abort is
  gone and the largest `-c` that survives such a call goes 190000 -> 215000. pp and tg unchanged (the split
  is faster per call: LM head 38.8 -> 36.4 ms at 65 columns); greedy output byte-identical on both models,
  KLD 1e-5 with top-1 identical everywhere. Kill switch `GGML_CUDA_CUBLAS_CHUNK_MB=0`.
- 2026-09-08: plan item J5 (measurement, no patch): `--spec-type draft-mtp` at the default
  `--spec-draft-n-max 3` is the right production setting (`--draft-p-min 0` is already the default on
  this base). 25k chat follow-ups 30.65 -> 45.75 t/s (+49%), a tool call 54.57 (1.81x), a fixed
  verbatim-echo prompt 32.4 -> 50.8 with byte-identical output; `ngram-mod` is -5.3% and not
  reproducible. Draft width is bounded by `n_rs_seq` (74.75 MiB per card per unit), not by the LM
  head, so patch 44 never fires for MTP. Patch 22's premise is dead (graph reuse already 99% with MTP
  on). Details in `~/p100-opt/j5/J5-notes.md`.
- 2026-09-09: measurement day, no patch. D4/E6 fusion census on 5b8bc7dd7 (tg step 31.30 ms, 1698
  launches, 18 distinct kernels, every adjacent-node pattern already fuses; glue 11.5%: the single-block
  5120-wide rms_norm 3.6% and the 335 quantize helpers 2.6%). B2 closed by design note (fusion only for
  1-column matvecs, 0.5% ceiling). E7 (multi-block rms_norm) and E8 (GLU writes the matvec activation)
  built, measured and rejected, see the section above. Plan gains items E7/E8 (closed), PL1-PL3 (power
  limit sweep and root-only host/GPU state knobs, scheduled last) and gotchas 35-40.
- 2026-09-09 (later): all remaining code items deferred (plan section 'Deferred code items'). Root session
  PL1-PL3 measured: power limit only clips pp (tg flat to 175 W, cards draw ~155 W at tg), persistence
  mode is a no-op on this host (display card keeps the driver loaded), governor and C1E knobs are zero.
  Plan section 7 holds the recommended production configuration (deliverable 4); gotchas 41-44.
- 2026-09-09 (wrap-up): `P100-README.md` added as the quick start for building and serving from this
  branch. The user's wall meter confirmed the power sweep (no change in system draw until 175 W). The
  testing phase is closed; remaining code items stay deferred.
- 2026-10-06: rebased onto `6753a033f` (`b11436` + 3, 680 upstream commits) as `p100-b11436`; resolutions
  and the upstream changes that matter are in "Rebase onto 6753a033f (b11436)". Validated on krk-lab
  (`~/p100-opt/b11436/REPORT.md`): build without warnings; `test-backend-ops` 17682/17682 on CUDA0 and
  CUDA1; `check6.sh` equal to the b10758 run in all 44 rows; fusions 19, 20, 23, 24, 25, 27 fire with
  the b10758 per-token counts, upstream's RMS_NORM+SCALE fuses all 96 q/k norms, 18's L2 part is dead;
  greedy byte-identical to stock upstream with `GGML_CUDA_DISABLE_MMVQ_F16_K=1 GGML_CUDA_FATTN_TILE_LEGACY=1`
  (22k-token prompt) and on short prompts in every arm, Gemma 4 chat byte-identical across arms, no
  `a16k_check` line; perplexity 5.8752 vs 5.8752 stock at `-ub 2048` (40 chunks) and 5.4066 vs 5.4030
  (+0.07%) at `-ub 1` (10 chunks); MTP 47-64 t/s, acceptance 0.60-0.95; a 53k-token conversation with
  12 near-exact prefix hits ran without an assert. `test-llama-archs` crashed intermittently (4 of 15),
  also on b10758 (1 of 4): fixed by new local patch 45. Patch 39's convert half dropped (#29155 equal).
  Bench, median of 10 alternated runs, `-sm tensor -fa on`, old = 47ec3fc56 rebuilt clean:

      Qwen3.8-27B UD-Q4_K_M   stock 6753a033f   p100-b11436   p100-b10758   new vs old
      pp512  (ub 512)              249.55          256.33        248.98        +2.95%
      pp2048 (ub 2048)             444.91          453.27        455.34        -0.45%
      tg128                         22.12           32.45         32.57        -0.37%
      tg128 at depth 16384          21.47           31.27         31.38        -0.35%
      Gemma 4 31B UD-Q4_K_XL
      pp2048 (ub 2048)             379.88          386.78        388.87        -0.54%
      tg128                         18.04           29.26         29.34        -0.27%

  The qwen35 tg loss matches the 48 extra launches per token from #28068 (rebase section); the Gemma tg
  and the pp2048 losses are not explained yet. Stock upstream's own pp2048 rose ~5% since b10758, so the
  branch's pp lead over stock is now +1.9% (tg lead +47% / +62%). Server follow-ups on a 23.6k chat:
  prompt phase 425.7 ms (stock 1299.6 ms), see section 37 for the checkpoint memory.
- 2026-10-06 (later): final tip with patch 45 and the trimmed 39, confirmed on krk-lab against the
  validated tree above (v1): `test-backend-ops` 17682/17682 on both cards, `test-llama-archs` 6 of 6
  full runs clean (v1: 4 of 15 crashed), greedy byte-identical to stock upstream with the two switches
  and to v1 without them, the 53k-token prefix-hit check clean (follow-up prompt phase 445.4 vs 445.5 ms).
  Alternated bench v1 / v2: pp512 256.44 / 256.61, pp2048 454.85 / 455.40, tg128 32.49 / 32.53 t/s, all
  inside the spread.
- 2026-10-15: production config check (plan item C9, report `~/p100-opt/kvq8/REPORT.md` on krk-lab,
  measurement only, no code change). The user's production line (Qwen3.8-27B UD-Q6_K, `-ctk/-ctv q8_0`,
  `-c 145000`, MTP width 3, `-sm tensor`) runs on this branch: 139472-token fill and two prefix-hit
  follow-ups clean, 16181 of 16269 MiB per card at peak (147500 runs, 150000 aborts on the first decode).
  FLASH_ATTN_EXT 3991/3991; greedy with q8_0 byte-identical to stock with the two switches (284-token and
  31.6k-token prompts); perplexity q8_0 6.0922 branch = stock, F16 6.0851. q8_0 vs F16 on Q6_K: pp equal,
  MTP tg 0.99x / ~0.95x / 0.89x at depth 0 / 32k / ~100k, plain tg 0.71x at 100k. Q4_K_M + F16 at
  `-c 160000` is 22-35% faster than the production line. The docs' claim that `-sm tensor` refuses
  quantized KV was wrong since upstream #23792 (b9455) and is corrected in the plan (area C, H5, C7,
  gotchas 12/15/32, section 7) and the README.
- 2026-10-16: rebased onto `f12aaa344` (tag b11682, 243 upstream commits) as `p100-b11682`; resolutions,
  the patch 24 gather fix, the 18 / 15 guards and the dropped 08 are in "Rebase onto f12aaa344 (b11682)".
  Validated on krk-lab (`~/p100-opt/b11682/REPORT.md`): build without warnings; `test-backend-ops`
  18535/18535 on CUDA0 and CUDA1; `check6.sh` identical to b11436 in all 44 rows; `test-llama-archs`
  10 of 10 full runs clean (521 cases); fusion counts per token equal to b11436 (1752.8 kernels per token
  per card against 1751.8); greedy byte-identical to stock b11682 with `GGML_CUDA_DISABLE_MMVQ_F16_K=1
  GGML_CUDA_FATTN_TILE_LEGACY=1` in 4 of 4 (Q4_K_M F16 and Q6_K q8_0, 284- and 22054-token prompts), no
  `a16k_check` line; perplexity branch = stock to four decimals (Q4_K_M F16 6.0638, Q6_K q8_0 6.1016; the
  shift from 6.0806 / 6.0922 is upstream's, stock 6753a033f reproduces the old Q4 value). Server: 23.6k
  chat follow-ups at 425.9 ms prompt phase (b11436 426.9, stock 1291.4) with the same checkpoint events,
  a 53k-token conversation with 12 near-exact prefix hits clean, slot save/restore round trips identical
  on the production line (with MTP draft state), Q4 and stock. Production option A: 139.5k fill and two
  prefix hits clean, peak 16181 MiB per card (unchanged). Bench, median of 10 alternated runs, `-sm tensor
  -fa on`:

      Qwen3.8-27B UD-Q4_K_M   stock b11682   p100-b11682   p100-b11436   new vs old
      pp512  (ub 512)              253.19         261.02        256.69        +1.69%
      pp2048 (ub 2048)             457.81         465.25        454.72        +2.32%
      tg128                         22.14          32.11         32.55        -1.35%
      tg128 at depth 16384          21.55          30.89         31.24        -1.12%
      Qwen3.8-27B UD-Q6_K, q8_0 KV
      pp2048                       458.99         461.95        451.57        +2.30%
      tg128                         17.30          24.38         24.62        -0.97%
      Gemma 4 31B UD-Q4_K_XL
      pp2048                       383.43         390.19        388.40        +0.46%
      tg128                         18.11          29.11         29.29        -0.61%

  The tg loss is #28175 (norm registers, all models) and #30087 (GDN four columns per warp with the
  patch 24 gather, qwen35); patch 46 (2026-11-09) wins most of it back. `-ctkd/-ctvd q8_0` on option A
  aborts on the first request at `-c 145000` (rebase section).
- 2026-11-09: local patch 46 (`p100x: 46-norm-gdn-decode`, written 2026-10-16) validated on krk-lab
  (`~/p100-opt/b11682/REPORT-46.md`): build without warnings; `test-backend-ops` 18535/18535 on CUDA0
  and CUDA1; `test-llama-archs` 5 of 5 full runs clean; greedy byte-identical to stock b11682 in 4 of 4
  (Q4_K_M F16 and Q6_K q8_0, short and 22k-token prompts) with `GGML_CUDA_DISABLE_MMVQ_F16_K=1
  GGML_CUDA_FATTN_TILE_LEGACY=1 GGML_CUDA_GDN_COLS_PER_WARP=4` (the two-switch set also matched here, but
  it does not pin the GDN reduction order); with defaults the Q6_K q8_0 short reply now leaves stock
  ~24 tokens in (rebased branch: ~87), the other three equal stock. Perplexity unchanged (Q4_K_M F16
  6.0638, Q6_K q8_0 6.1016; stock 6753a033f gives 6.0922 for Q6_K q8_0, so both base shifts are
  upstream's). MTP smoke on the production line +1.14% at equal acceptance with identical text; server
  follow-up chain, checkpoint kill-switch arm (710 ms, b11436 704) and the 53k prefix-hit shape clean
  with the same checkpoint events; option A 139.5k fill clean at the same 16181 MiB peak per card.
  Bench same session, alternated: tg128 32.42 vs 32.10 t/s (+1.0%), at depth 16384 31.19 vs 30.86
  (+1.07%); earlier A/B: Q6_K q8_0 tg128 +0.74%, Gemma +0.17%, pp +0.14-0.23%. Production
  `/home/krk/llama.cpp` switched to `p100-b11682` (old binaries in `build-p100-b11436`).
- 2026-11-09: rebased onto `d78f4255d` (tag b12212, 530 upstream commits) as `p100-b12212`; resolutions
  (norm group on #29720, 31/37 on #30137's shared checkpoints, the gist next to #30499/#31447, 02 on
  #30517) are in "Rebase onto d78f4255d (b12212)". Build without warnings (host and CUDA).
- 2026-11-10: `p100-b12212` validated on krk-lab (`~/p100-opt/b12212/REPORT.md`, code `889363bd7`):
  build without warnings; `test-backend-ops` 19680/19680 on CUDA0 and CUDA1; `test-llama-archs` 10 of 10
  full runs clean (570 cases, Gemma 4 included; stock 3 of 3); `check6.sh`: `p100-b11682` reproduces its
  own 44 rows, the tile-legacy switch equals stock in 22 of 22, the patched rows keep their error pattern
  (the reference moved with the base). Fusion counts per token equal `p100-b11682`; 1736.8 kernels per
  token per card against 1752.8 (-16: upstream fuses the K/V SET_ROWS pair). With MTP, 18 no longer
  fires (rebase section). Greedy byte-identical to stock b12212 in 4 of 4 (Q4_K_M F16 and Q6_K q8_0,
  284- and 22054-token prompts) with `GGML_CUDA_DISABLE_MMVQ_F16_K=1 GGML_CUDA_FATTN_TILE_LEGACY=1
  GGML_CUDA_GDN_COLS_PER_WARP=4 GGML_CUDA_DISABLE_FUSE_PRE_ADD=1`, 4 of 4 also without the last switch
  and with branch defaults; no `a16k_check` line (Q4, Q6, Q6 q8_0 chat, Gemma chat). Perplexity
  references: Q4_K_M F16 6.0663 (= stock), Q6_K q8_0 6.0782 (stock 6.0940; 19 off = stock in every
  chunk). Server: j6 follow-ups 500.5 ms prompt phase (b11682 426.4, stock 1449.2; the +75 ms is
  #30137, patch 47), same checkpoint events and edit-case prompt_n as b11682; the 53k prefix-hit shape
  with 12 near-exact hits clean; slot save/restore round trips identical on the production line (q8_0
  KV, #30541, draft state included), Q4 and stock; the prompt-cache scenario (conversation A pushed
  into the cache by B, then both continue) 6 of 6 continuations equal to a cold control with 0 asserts,
  and with 8 checkpoints the shared case where 37 skips the recycle (`use_count = 2`). Production
  option A: 139.5k fill and two prefix hits clean, peak 16187 MiB per card (+6 from the base, 82 MiB
  left). MTP chat -0.3% against `p100-b11682` at equal acceptance and identical text. Flash attention over
  K/V rows (#29510) reports itself disabled. Bench, median of 10 alternated runs, `-sm tensor -fa on`:

      Qwen3.8-27B UD-Q4_K_M   stock b12212   p100-b12212   p100-b11682   new vs old
      pp512  (ub 512)              254.57         262.40        261.42        +0.37%
      pp2048 (ub 2048)             462.23         470.19        465.98        +0.90%
      tg128                         22.94          32.90         32.36        +1.67%
      tg128 at depth 16384          22.22          31.61         31.24        +1.18%
      Qwen3.8-27B UD-Q6_K, q8_0 KV
      pp2048                       463.95         467.65        462.80        +1.05%
      tg128                         19.49          24.68         24.56        +0.49%
      Gemma 4 31B UD-Q4_K_XL
      pp2048                       386.99         392.67        391.05        +0.41%
      tg128                         18.90          29.58         29.14        +1.51%

  Upstream's share: `mul_mat_vec_q` 38.37 -> 36.83 us per call (#30517), the float4 norms (#29720) and
  the K/V SET_ROWS fusion. Q3_K int8 MMVQ at 5-8 columns is 13-33% slower than `p100-b11682` and stock on
  this base, and at 2-4 columns faster than `p100-b11682` but 4-13% slower than stock (02 / 35 against
  #30517; only Qwen Q4_K_M's 7 Q3_K tensors, the production Q6_K has none; report only).
  Decisions (the user): 19 stays on; 46's no-loop variant taken back for the float4 kernels (Gemma tg
  -0.14% with it); new patch 47 for the #30137 checkpoint cost.
  Validation of those two changes at 0f47d2fe4 (`~/p100-opt/b12212/v2/REPORT.md`): all PASS.
  - Correctness: test-backend-ops 19680/19680 on both cards; test-llama-archs 570, 3 of 3 runs. Greedy
    output is unchanged in all 16 runs (v2 = v1 = stock, and = stock with the 4-switch set). Q6_K q8_0
    ppl 6.0782.
  - The float4 1024-thread norm kernels are stock's again: SASS identical, registers equal. Gemma tg128
    29.61 against 29.58 (+0.10%, separate spreads), pp2048 393.10 against 393.02. Qwen Q4 tg128 32.91,
    @16k 31.60, pp2048 469.24; Q6_K q8_0 tg128 24.71. All of these equal v1 within the spread.
  - Patch 47 (see its section): -15% per follow-up without MTP, -0.5% on the MTP production line, no
    effect on prompt-cache saves.
  - Production line: prompt cache 6/6 equal to cold, 0 asserts. Slot round trip a2 = a2ref. MTP text and
    acceptance equal v1. 15785 MiB per card after load, 16013/16015 after a 2-turn chat, both equal v1.
- 2026-11-11: the user kept patch 47 as is (on the production line it saves ~5 ms and costs nothing; it is
  the allocation point THP1 would use). `p100-b12212` pushed to the fork, production `/home/krk/llama.cpp`
  switched to it (old binaries in `build-p100-b11682`): Release build without warnings in 14 minutes, UI
  embedded; README smoke pp512 262.56, tg64 32.71 t/s (validation: 262.40, tg128 32.90), sensible text,
  no `a16k_check` line.
- 2026-11-11: new patch 48 (`p100x: 48-state-thp`, plan item THP1; section 48, report
  `~/p100-opt/thp1/REPORT.md`). Variants measured on krk-lab:

      fresh 150 MiB buffer, allocate + prefault + fill   CPU    GPU copy (D2H, pageable)
      47 (memset, 4 KiB)                                 88.4   93.5
      4 KiB + MADV_POPULATE_WRITE                        54.1   58.5
      2 MiB + memset / + populate                        44.6 / 38.3   48.5 / 42.3
      GLIBC_TUNABLES=glibc.malloc.hugetlb=1 (+ memset)   44.7   49.0
      recycled buffer                                    -      19.6

  Unguarded huge pages stall in synchronous compaction once the page cache fills the RAM: run Bdef had
  2908 stalls and checkpoints up to 599 ms; under a memory balloon, follow-ups reached 1359 ms median and
  2.2 s max. Hence the `/proc/buddyinfo` guard. The glibc tunable gives the same huge pages without
  code, but has no guard (pc1 run C1: 495 stalls, saves up to 332 ms) and +70-88 MiB RSS. It also made
  generation 0.4-0.9% faster, additive to 48; plan deferred item THP2 is to find which host buffer that is
  (closed 2026-11-12, see below).
  `--load-mode dio` (no async upload with `-sm tensor`: synchronous after O_DIRECT reads):

      cold Q6_K start      to /health   MemFree after load   page cache   free in 2 MiB blocks (Normal)
      mmap                 84.0 / 83.6 s   7.0 GB            22.8 GB       3.8 GB
      dio                  86.7 / 87.2 s  27.0 GB             2.8 GB       8.4 GB

  The same greedy texts and MTP acceptance in both modes, GPU memory +2 MiB. Host tensors (994.6 MiB)
  become a pinned `CUDA_Host` buffer instead of `CPU_Mapped`. With dio the stall sequence (production
  pcache, then a cold Q4 chain) ran with 0 stalls and all buffers in huge pages, and the unguarded
  variant was equal there (459.3 vs 460.6 ms), so the guard costs nothing. In router mode the child
  inherits `--load-mode dio`.

  On the user's go, production `/home/krk/llama.cpp` was rebuilt with 48 (`ebf55bed6`, incremental,
  0 warnings) and `--load-mode dio` was added to `~/llama-serve.sh` (backup
  `~/p100-opt/thp1/prod/llama-serve.sh.bak-20261111`). Smoke: pp512 262.68, tg64 32.72 t/s (before:
  262.56 / 32.71), no `a16k_check`. Production line with dio: up in 87 s; 2-turn chat with the same
  text, t/s and acceptance as before; checkpoints took 55.7 / 53.8 ms; 460 MiB in huge pages, 0
  fallbacks, 0 compaction stalls; 16015 MiB per card.
- 2026-11-12: plan item THP2 closed without a patch (report `~/p100-opt/thp2/REPORT.md`, Opus agent on
  krk-lab, build of `fd4af3665`). `GLIBC_TUNABLES=glibc.malloc.hugetlb=1` on top of patch 48, greedy
  512-token replies, identical texts and MTP acceptance in every run:

      ms per token                         base      tunable   difference
      Q4 MTP line, short prompts (4+4)     20.302    20.282    -0.10% (ranges overlap)
      Q4 MTP line, ~20k-token prompts      20.801    20.774    -0.13%
      llama-bench tg128 (no server/MTP)    30.436    30.411    -0.08%
      production line, dio (2+2)           23.448    23.404    -0.19%
      16-token replies, Q4 / production                        -0.54..-0.66% / -0.88%

  THP1's -0.9% was the per-request part (~1.5-2.5 ms per reply start). An LD_PRELOAD allocation spy
  found no owner: 0.35 allocations >= 64 KiB per generated token (one reused 80 KiB vector in
  `llama_batch_allocr::ubatch_add`), 0.2-0.8 minor faults per token, the sampler's `cur` holds only the
  prefiltered candidates, the output buffer is pinned `CUDA_Host`. Huge pages for every allocation
  >= 64 KiB (2.7 GB) gave +0.01%; the tunable with those allocations moved back to 4 KiB pages kept its
  gain (-0.16%); `MADV_HUGEPAGE` + `MADV_COLLAPSE` of the main heap alone after warm-up reproduced it
  (-0.13% / 16-token -0.53%, +22 MiB RSS against the tunable's +73). So it is the heap's small objects
  (~900-1500 mallocs per token). Not built: a guarded heap collapse (Linux >= 6.1, ~40 lines) for
  0.13-0.19%. On the dio production line the tunable ran with 0 compaction stalls and 0 fallbacks in 6
  runs (prompt-cache scenario included, MemFree >= 22 GB), +98..+108 MiB RSS; documented as an optional
  knob in P100-README section 3, not added to `~/llama-serve.sh`. No code or binary change.
- 2026-11-12: 19b, commit `p100x: 19b-pre-add-float4` (section 19b; report `~/p100-opt/19b/REPORT.md`,
  Opus agent on krk-lab, build of `fd4af3665` + the change). Patch 19's pre-add now runs on #29720's
  float4 path in upstream's summation order: logits byte-identical to stock on Q4_K_M F16 and Q6_K q8_0
  (ppl 6.0663 / 6.0940 in all 20 chunks), greedy = stock 4/4, pre-add 9.12 -> 6.75 us per decode call,
  tg128 +1.27% (Q4_K_M) / +1.23% (depth 16384) / +0.75% (Q6_K q8_0), MTP production line +0.65%, pp
  and Gemma 4 unchanged. test-backend-ops 19709/19709 on both cards (29 new `ADD_RMS_NORM_MUL` cases),
  test-llama-archs 3/3. Kill switch `GGML_CUDA_PRE_ADD_SCALAR=1`; the stock-math set drops
  `GGML_CUDA_DISABLE_FUSE_PRE_ADD=1`. Found on the way: with 19's scalar order Q4_K_M F16 already
  differed from stock in 18 of 20 chunks (chunk 1 5.1907 vs 5.2150); only the final ppl matched to four
  decimals (plan gotcha 49). Kept as its own commit (no history rewrite of the published branch); fold
  into 19 at the next rebase.
  On the user's go, production `/home/krk/llama.cpp` was fast-forwarded to `8b86aab05` and rebuilt
  incrementally (56 s, 0 warnings; no new fallback directory: `GGML_CUDA_PRE_ADD_SCALAR=1` is the old
  binary's behaviour). Smoke: pp512 262.69, tg64 33.04 t/s (before: 262.68 / 32.72), sensible text, no
  `a16k_check`. Not started serving.
- 2026-12-03: rebased onto `ee4671584` (tag b12949, 737 upstream commits) as `p100-b12949`; 19b folded into
  19; 24 and 25 dropped, 27 cut to its per-row concat (see "Rebase onto ee4671584 (b12949)"). Built on
  krk-lab (`~/p100-opt/b12949/build`): 0 warnings; every commit of the norm and fusion groups and every other
  resolved commit compiled on its own. `test-backend-ops` 22438/22438 on both cards, `test-llama-archs`
  604/604. GPU validation with the models (Opus agent, `~/p100-opt/b12949/REPORT.md`; the models read
  from the failing data SSD at 3.0 Gbps under a stop-on-any-new-disk-line rule, one stop at 11:19 for
  readahead errors of the first read, then clean): all PASS, details in the rebase section. Against
  `p100-b12212`: tg128 +1.14% (Q4_K_M), +1.06% at depth 16384, +0.68% (Q6_K q8_0), Gemma 4 +0.44%, pp
  +0.2% to +1.1%; perplexity equal to stock in every chunk (Q4_K_M 6.0681, Q6_K q8_0 6.0869); 218 MiB less
  per card. The census confirmed the drops: no per-layer state gather at steady decode, 0 snapshot copies.
  The MTP production line came out 1.6% below b12212: 46's one-column GDN lost inside #31669's replay loop.
  Fixed in 46 the same day (a second Opus agent, `~/p100-opt/b12949/REPORT-fix46.md`): one column only
  without a replay and up to 2 tokens; MTP line +0.91%, now -0.70% against b12212 (plan item RG), tg
  unchanged. Open: with the stock-math set the server's MTP path does not reproduce stock (plan item
  SW3S).
  On the user's go, pushed to the fork and production `/home/krk/llama.cpp` switched to `p100-b12949`
  (`2b392db0b`, README step 1): full rebuild 21 min, 0 warnings; the b12212 binaries kept as
  `build-p100-b12212` (`build-p100-b11682` is still there too). Smoke: pp512 263.05, tg64 33.40 t/s
  (b12212 production: 262.69 / 33.04), text equal to stock's, no `a16k_check`. Not started serving.
- 2026-12-04: plan item SW3S closed with no code change. An Opus agent ran a runtime bisect, arms stock b12949
  and the production code (`~/p100-opt/b12949/sw3s/REPORT-sw3s.md`).
  - Cause: patch 35, not state carried between requests. Each request alone on a fresh server, `cache_prompt:
    false` and `--cache-ram 0` all keep the same stock-vs-branch difference. The `-lv 4` checkpoint events
    and batch splits are identical in both arms.
  - Mechanism: the server decodes every prompt as `[0, n-4)` + `[n-4, n)` (upstream's checkpoint split). The
    smoke's first batches are 27, 22, 21 and 26 columns. Patch 35 runs them on chunked MMVQ (ceiling 32 for Q6_K
    and Q8_0) where stock dequantizes for cuBLAS. The branch's 208 MiB lower peak per card in that smoke is
    that F16 buffer.
  - Evidence: the three switches plus `GGML_CUDA_MMVQ_MAX_COLS_SM60=8` give stock in all 4 requests (two
    runs). Every other kill switch, and all of them together without 35, leave the three-switch result. The
    flip sits at the batch width. `llama-completion` on request 1's 26-token prompt diverges the same way.
  - Why earlier checks passed: they never had a batch of 9-64 tokens (284- and 315-token prompts, 1-4
    columns at decode).
  - Consequence: the stock-math set is four switches from now on (test checklist, README section 4). It is a
    numerical difference, the one section 35 documents, with no state involved.
  - Disk: one deliberate read of the Q6_K file at 6.0 Gbps (3 BadCRC link resets and 4 readahead I/O errors;
    the link stayed at 6.0 Gbps), then 0 disk lines.
  - Upstream side note, the same code in both arms: in stock, request 1's draft acceptance depends on the
    request before it (151/258 alone or first, 150/261 after another request, same text). The likely cause is
    the MTP draft's `pending_h` (`common/speculative.cpp`), which `begin()` does not reset; not proven. So
    compare acceptance only at equal request order, as t6 does.
- 2026-12-04: rebase onto `72a780e6a` (b12974, 25 upstream commits) as `p100-b12974`, for #33626 (Qwen4-35B-A3B,
  arch `qwen4exp`). 04 dropped as superseded by #33389 (upstream's flat concat kernel); 27 resolved, unchanged.
  Validated on krk-lab by an Opus agent (`~/p100-opt/r12974/REPORT.md`, section "Rebase onto 72a780e6a
  (b12974)"): 0 warnings, test-backend-ops 22495 per card, test-llama-archs 604 with qwen4exp; on the Q6_K q8_0
  production line the outputs equal the production code's (greedy, perplexity, MTP smoke) and, with the four
  switches, stock's; speed level (pp2048 -0.06%, tg128 0.00%, MTP -0.03%). Two findings for the plan: dropping
  04 leaves upstream's flat kernel at ne0 <= 128 where 04 went to 255 (pp200 -0.25% without MTP, item CW), and
  upstream skips qwen4exp's draft-rollback check under `-sm tensor` because the meta backend aborts there
  (item Q4B).
- 2026-12-04: on the user's go, production `/home/krk/llama.cpp` switched to `p100-b12974` (02f0a7c41, README step 1):
  rebuild 22 min, 0 warnings, the b12949 binaries kept as `build-p100-b12949`. Smoke on the cached Q6_K model: the
  `GGML_A16K_CHECK=1` raw sample equals the validation's (6d52f4fc, 0 lines), pp2048 471.45, tg128 25.09 t/s. Not
  started serving.
- 2026-12-04: Qwen4-35B-A3B bring-up (plan item Q4B, Opus agent, `~/p100-opt/q4b/REPORT.md`).
  - The UD-Q4_K_M files match Hugging Face's sha256. The engram table (`per_layer_token_embd`, 10986.57 MiB) sits in
    a CPU buffer without `-ot`. b12974 defaults to `--lazy-mode auto`, which would read it row by row from disk;
    with `--load-mode dio --lazy-mode off` the data SSD is not read during generation.
  - Perplexity (wikitext-2, 20 chunks): 6.5656 on stock and branch, all chunks identical. `-sm tensor` without MTP:
    pp512 +9.5%, pp2048 +0.2%, tg128 +2.2% (46.48 vs 45.47 t/s) against stock.
  - MTP on `-sm tensor` works upstream (rejected drafts and rollbacks included), against the test-llama-archs
    TODO. The branch aborted at request 1 in the gist's scratch pool: patch 49. The four-switch stock-math set did
    not reproduce stock on the MTP path: patch 05, knob in patch 50.
  - Patches 49 and 50 validated the same day (`~/p100-opt/p49/REPORT.md`, sections 49 and 50): the production line
    runs, two loads byte-identical; five switches equal stock in all 7 requests; Qwen3.8 MTP smoke unchanged. With
    identical output the branch is 14-22% faster than stock on MTP decode.
  - Production line found: `-sm tensor` + draft-mtp, `-c 98304`, `--cache-ram 8192`: peak 15769 MiB per card after
    an 88k fill, lowest MemAvailable 12.3 GB (with the 2.46 GB state of the 88k prompt cached). The largest `-c` is
    about 110k: the CUDA pool grows ~0.5 GB per card at the first long prompt whatever `-c` is.
    `--spec-draft-n-max 2`: same text, +10% mean (6 of 7 requests faster), not yet tested with a fill.
  - Disk: the sha256 read gave 4 BadCRC link resets and libata limited the link to 3.0 Gbps (12:58); after that
    18 Qwen4 loads, one Q6_K read and load, 0 disk lines.
- 2026-12-04: on the user's go, production updated to `p100-b12974` 16dfef4cf (patches 49 and 50): incremental
  rebuild 74 s, 0 warnings; smoke on Q6_K: A16K sample 6d52f4fc as before, 0 lines, pp2048 471.88, tg128 25.09 t/s.
- 2026-12-04: on the user's request `~/llama-serve.sh` moved every per-model flag into a router presets file,
  `~/llama-models.ini` (P100-README section 3). MTP now applies only to the models with an MTP head: before, every other
  model failed to load with "failed to create MTP context". Checked with router dry runs on a spare port (`GET /models`
  lists each model's merged arguments); no model was loaded.
- 2026-12-04: plan item KVC (Opus agent, `~/p100-opt/kvc/REPORT.md`): Qwen4 context against KV type and ubatch.
  q8_0 KV at `-ub 1024` holds `-c 186368` with MTP; F16 at `-ub 1024` holds 153600. q8_0's quality was not measurably
  different from F16. The user chose q8_0 at 186368, now in the presets file (P100-README section 3a).
- 2026-12-04: plan item TC (Opus agent, `~/p100-opt/tc/REPORT.md`): Qwen4 tool calls with the GGUF's own template on
  the production line. Qwen3-Coder XML parser, 447 requests, 0 parse or server errors with `tool_choice` auto, and
  the 6-tool agent loop 5/5. Limits:
  - Qwen4 drops a written file's final newline (model behaviour, client fix);
  - `tool_choice` required, named function and none are broken in `common/parsers/qwen3-coder.cpp` (plan item TCU);
  - a value line that is exactly `</parameter>` cannot pass.
  Qwen3.8 with the user's template uses the same parser. The template needs no change (P100-README section 3a).
- 2026-12-10: plan item NVM, the data disk. `/mnt/hdd` is now the new NVMe (MSI M450 500 GB on a PCIe 3.0 x4 adapter
  in slot 4, CPU root port 00:01.0, link Gen3 x4). It was formatted with 4 KiB LBAs, GPT and ext4 (`-m 0`). 378 GB were
  copied from the old SATA SSD with `rsync -aHAX` in 42 min. The old disk reset its link 4 times again and fell to
  3.0 Gbps; there were only readahead I/O errors and no filesystem error. Verified: all 23 HF blobs hash to their names,
  and `rsync -c` found 0 differences in the rest. fstab mounts the NVMe at `/mnt/hdd` (old line commented out, backup
  `/etc/fstab.bak-2026-12-10`); the old disk stays unmounted. The disk rule and the load budgets of the earlier agent
  briefs no longer apply. Scripts and logs: `~/p100-opt/nvme-test/`.
  - fio on the empty drive (direct I/O, io_uring): sequential read 3279 MB/s (1733 MB/s at queue depth 1), sequential
    write 2335 MB/s and 2287 MB/s over 96 GiB (no SLC cache cliff), 4 KiB random read 402k IOPS (57 us at queue
    depth 1), 4 KiB random write 186k IOPS.
  - Readahead: a buffered cold read of a 23.6 GB blob runs at 991 MB/s with the default 128 KB and at 2.3 GB/s with
    4 MB (8 MB is not faster). A cold Qwen3.6-27B Q4_K_M load plus 1 token (mmap, both P100s) takes 20.7 s with 128 KB
    and 11.1 s with 4 MB; dio takes 10.1 s at any readahead, a warm start 4.2 s. A udev rule
    (`/etc/udev/rules.d/60-nvme-readahead.rules`) sets 4 MB on every NVMe disk at boot. llama.cpp madvises lazy tensor
    ranges `MADV_RANDOM`, so the larger readahead does not apply to them.
  - Temperature (the drive throttles at 81 and 83 C): 26-44 C under fio, the copy and the verify with idle GPUs.
    Both P100s at ~200 W alone left it at 34-42 C. The P100s plus 5 min of 2.5 GB/s reads took it to 77 C, still
    rising ~1 C per minute, with no throttle event. Model loads stay far below that; long reads during generation
    (lazy mode) need a temperature check.
- 2026-12-10: plan item NVM, Qwen4 on the NVMe (Opus agent, `~/p100-opt/nvm/REPORT.md`).
  - Cold start on the production line (`dio`, lazy off, all files evicted first): 29.1 s to ready (3 runs 28.4-29.4;
    ~150 s on the old SATA SSD), tensor load 26.2 s, first token 0.56-0.71 s. Split 1 reads at ~1.75 GB/s, the
    engram table into host RAM at only ~1.0 GB/s (plan item TBL). mmap with lazy off thrashes, because the files are
    35.2 GB and the host has 31 GB: cold starts read 36-52 GB, and the first request re-reads the table (first token
    2.2-2.9 s).
  - `--lazy-mode auto`, with mmap and with dio. dio + lazy works although the help says lazy needs mmap; the loader
    maps the lazy tensor in any load mode. Only `per_layer_token_embd` is lazy. All 27 md5s equal production (q4client
    7/7 and 20 own requests), and so do the MTP drafts and acceptance. Host RAM: RssAnon 1.5 GB instead of 12.5 GB
    after load, ~11 GB more available. Ready in 15.7 s (mmap) or 16.9 s (dio).
  - The cost of lazy auto: decode -9 to -10% on short text whose table rows are not cached, -7.3% at 66k depth, -8 to
    -11% on q4client; repeated text runs at production speed. Per generated token the NVMe gets ~25 single-page
    random reads (~100 KB, ~1.4k reads/s, ~5-6 MB/s). With mmap the page cache keeps split 1 and pushes the table out
    (2.6 GB -> 0.26 GB cached), so repeated text goes cold again; with dio the cached table only grows (2.84 GB).
  - Patch 48 under mmap: free 2 MiB blocks fall from ~15.7 GB to ~0.1 GB, and the requests get 1031 huge-page
    allocations instead of 2792. Fresh checkpoint 51.4 -> 59.1 ms, follow-up 291 -> 311 ms, 66k prompt-cache save
    621 -> 782 ms. dio + lazy auto matches production.
  - Decision: production keeps `dio` + lazy off; dio + lazy auto (one preset line) is the fallback if host RAM runs
    short. NVMe 41-54 C in all runs (6 min of lazy decode: 45-51 C).
  - Incident: one start with the router child's literal args (`--hf-repo`, not offline) found unsloth's 2026-12-07
    replacement of split 1 and started downloading it into the production cache. `refs/main` moved to the new
    revision, and `--cache-list` stopped listing Qwen4. The agent killed the server and restored `refs/main` to
    85a51187. A 16.5 GB partial blob and its lock file remain (plan item HFU).
- 2026-12-10: plan item HFU, on the user's request (`~/p100-opt/hfu/`).
  - Offline router: `~/llama-serve.sh` sets `LLAMA_ARG_OFFLINE=1` (backup `~/llama-serve.sh.bak-2026-12-10`). A copy
    of the script on 127.0.0.1:18080 loaded Qwen4: the child process had the variable and kept `--hf-repo`, and the
    cache stayed byte-identical.
  - Qwen4 update taken on purpose. `llama download -hf unsloth/Qwen4-35B-A3B-GGUF:Q4_K_M` resumed the 16.5 GB partial
    blob, finished in ~2 min and moved `refs/main` to 3260a77d. Split 1 now resolves to sha256 d37d1909, which the blob
    hashes to; split 2 and the mmproj blobs are unchanged.
  - What changed (gguf-py, per-tensor byte compare): only the MTP block `blk.40` (`nextn_predict_layers` 1,
    `block_count` 41), 30 of 911 tensors, 0.59 GB. The metadata is identical, and blocks 0-39 are byte-identical.
  - Production line, old and new split 1 back to back (direct server, same args, no verbose log): q4client md5s 7/7
    identical (the seeded temperature-1 request too), draft acceptance 0.433 -> 0.545, decode 60.56 -> 69.20 t/s
    (+14.3%; per request +9.7% to +29.7%). The same set through the offline router: the same md5s and speed. The old
    snapshot 85a51187 and its split 1 blob were then deleted on the user's request (23.7 GB; Hugging Face still has
    it under that commit).
- 2026-12-10: model cleanup on krk-lab, on the user's request. Deleted Qwen3.6-27B (Q4_K_M, Q6_K) and Qwen3.6-35B-A3B
  (UD-Q4_K_M), 60 GB; nothing in the presets file or the serve script used them. The plan's `MODEL_MOE` now points to
  Qwen4-35B-A3B. The router lists 6 models: Qwen4-35B-A3B Q4_K_M, Qwen3.8-27B Q6_K, gemma-4-31B Q4_K_XL, gemma-4-12b
  Q4_0, Qwen3.5-9B Q6_K and BF16. Qwen3.8-27B keeps all 3 snapshots and 6 quants. `/mnt/hdd`: 294 GB used, 165 GB
  free. Reports on krk-lab: `~/p100-opt/nvme-test/REPORT.md` (migration, fio, readahead, heat) and
  `~/p100-opt/hfu/REPORT.md` (offline router, Qwen4 update); storage section 3a added to `~/p100-opt/P100-HARDWARE.md`.
- 2026-12-11: plan item Q4Q, on the user's request (Opus agent, `~/p100-opt/q4q/REPORT.md`).
  - Estimate first, from the GGUF headers (HTTP range reads) and the `-sm tensor` split rules in `src/llama-model.cpp`.
    Maximum `-c` with MTP and q8_0 KV: ~165k for UD-Q4_K_XL, ~90k for UD-Q5_K_XL, ~55k for UD-Q6_K, ~27k for
    UD-Q6_K_XL (plan item Q4Q).
  - UD-Q4_K_XL downloaded with `llama download -hf unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL`. Only split 1 came over the
    network (24.7 GB, sha256 df7f699d verified). Split 2 links to the existing IQ4_NL table blob, which has the same
    sha256. `/mnt/hdd`: 142 GB free.
  - Measured against Q4_K_M on the production line. `-c 157696` verified (432 MiB free per card at the peak of a 145k
    fill). MTP decode 66.58 against 69.03 t/s (-3.6%, acceptance 0.517 against 0.545). Without MTP the speed is equal.
    Perplexity on wiki.test (145 chunks, paired): 6.6515 against 6.6392 (+0.19%, 95% CI excludes 0).
  - `~/llama-models.ini` gained the section `[unsloth/Qwen4-35B-A3B-GGUF:Q4_K_XL]`: the Q4_K_M line with
    `c = 157696`. The other sections did not change. Backups are in `~/p100-opt/q4q/`, and a router dry run on
    127.0.0.1:18080 showed the merged arguments. Production stays on Q4_K_M.
- 2026-12-14: rebase onto `0c3b20525` (tag b13263, 289 upstream commits) as `p100-b13263`. 23 dropped as
  superseded by #33868 (GDN prologue fusion); 10, 15, 18, 19, 21, 31, 37, 40, 42 and 46 resolved; 46 fixed
  after validation (upstream's prologue launch ran 4 columns per warp on 46's one-column grid). Validated on
  krk-lab by an Opus agent (`~/p100-opt/r13263/REPORT.md`, section "Rebase onto 0c3b20525 (b13263)"): 0
  warnings, test-backend-ops 23694 per card, test-llama-archs 608; with the five switches the Qwen4 production
  line equals stock (plus `LLAMA_SERVER_CKPT_LEGACY=1` on follow-ups); the 27B line equals the production
  code. Upstream changed Qwen4's numerics and MTP acceptance (0.545 -> 0.515 on q4client), so the Qwen4
  production line is 2.0% slower than `p100-b12974` although a verify step is 1.8% faster; the 27B line is
  level. Production not switched.
- 2026-12-16: plan item MTPA (Opus agent, `~/p100-opt/mtpa/REPORT.md`) and patch `p100x: 51-qwen4-mtp-hnorm`. On 192
  prompts b13263 accepts fewer Qwen4 drafts than b12974 (greedy 0.559 against 0.590, production sampling 0.445 against
  0.464). Two thirds of it is upstream #33778; #33702 has no effect. 51 undoes #33778 by default, with
  `LLAMA_QWEN4_MTP_HNORM_FULL=1` as the kill switch: same text on 192/192 prompts, decode +2.5% greedy and +1.9%
  sampled, level with b12974. Validated on krk-lab (`~/p100-opt/p51/`).
- 2026-12-16: on the user's go, production `/home/krk/llama.cpp` switched to `p100-b13263` (56da0ba80, README step 1):
  rebuild 22 min, 0 warnings, the b12974 binaries kept as `build-p100-b12974`. test-llama-archs 608 OK,
  `GDN_PROLOGUE` 10/10. 27B Q4_K_M: pp512 264.27, tg64 33.24 t/s, 0 `a16k_check:` lines. The command of
  `~/llama-serve.sh` on 127.0.0.1:18080, with the unchanged presets file: Qwen4 on every 6th MTPA prompt, text equal to
  the patch 51 validation on 33/33 requests, greedy and sampled, 71.90 and 61.84 t/s, peak 15831 MiB per card. The
  draft counts equal the test build's when that gets the same request order (33/33), not across orders (plan gotcha
  52). 27B Q6_K q4client 7/7 equal to the b13263 validation in text and draft counts, 43.46 t/s. Not started serving.
- 2026-12-21: plan item MGL, on the user's request (`~/p100-opt/mgl/REPORT.md`, README section 3b). The user's new
  Muse Glimmer 1.5 30B UD-Q4_K_XL failed to load: the router auto-loads its mmproj, and projector type
  `muse-glimmer-1.5` needs upstream #35153 (b13489). Text only for now. With the user's OK, `~/llama-models.ini` got a
  Muse Glimmer section (`mmproj-auto = 0`, `c = 786432`, `parallel = 3`) and `[*] parallel = 1`, and `--parallel 1` left
  `~/llama-serve.sh` (backups `.bak-2026-12-21` of both, the INI one from before the first change). Checked with the
  script's command on 127.0.0.1:18080: every other model keeps its merged arguments and 1 slot; Muse Glimmer loads
  with 3 x 262144 slots and answers 3 concurrent requests, 12.5 GB per card.
- 2026-12-21: plan item PAR, on the user's request (`~/p100-opt/q4par/REPORT.md`, README section 3a "Two slots"). Qwen4
  with `--parallel 2` on the production binaries: `-c 204800` verified with both slots filled to 93-95k (peak 15801 MiB
  per card, needles exact); one request at a time is as fast as with one slot, two concurrent decodes give x1.22 in
  total (x1.12 at 32k depth), prompts gain nothing. Not put in the INI.
  Without MTP the maximum is `-c 286720` with 1 slot or `-c 307200` with 2 slots (fills 264k and 2 x 140k: needles
  exact, peak 15645 MiB per card); decode alone 44-46 t/s, two at once x1.83 in total (84.2 t/s, the same as with
  MTP), prompts 10% faster. Not put in the INI.
- 2026-12-28: plan item DFL, on the user's request (`~/p100-opt/dfl/REPORT.md`, README section 3b) and patch
  `p100x: 52-dflash-sm-tensor-head` (8ac874af8). unsloth's DFlash2 drafter for Muse Glimmer 1.5 (Q4_K_M from the repo
  root, Q8_0 from `dflash/`, sha256 checked) aborted at load under `-sm tensor`: the draft's `ggml_top_k` over the
  target's vocab-split LM head (plan gotcha 53). 52 mirrors the head when a DFlash-family draft runs with `-sm
  tensor`. Measured with CPU-only `libllama` / `libllama-common` builds on the production binaries: n_max 3 is the
  fastest, one stream 39.1 -> 51.8 t/s, 32.9 -> 48.6 t/s at 30k depth, 3 concurrent requests -21% in total. `-sm layer`
  aborts for this model with or without a draft (gotcha 54, upstream `f8de65784`). With the user's OK: pushed, production
  `/home/krk/llama.cpp` fast-forwarded to 8ac874af8 and rebuilt incrementally (30 s, 0 warnings, old `libllama` /
  `libllama-common` kept in `~/p100-opt/dfl/prod-libs-56da0ba80/`), test-llama-archs 608 OK. `~/llama-models.ini` (backup
  `.bak-2026-12-28`): Muse Glimmer now one slot of 786432 at ub 1024 with the drafter (`spec-type = draft-dflash`,
  `spec-draft-n-max = 3`, `spec-draft-n-ubatch = 512`). The script's command on 127.0.0.1:18080: Muse loads 1 x 786432
  with DFlash2 (55.9 t/s on a code prompt, 15.5 GB per card), Qwen4 unchanged (`draft-mtp`, 82.3 t/s, 15.6 GB), every
  other model keeps its arguments. The production Muse line with a 324789-token prompt: 172 t/s over the prompt (31
  min), then 35.5 t/s at that depth (acceptance 0.74), peak 15583 MiB per card. The mmproj Q8_0 that the drafter download pulled in was deleted.
  Not started serving.
