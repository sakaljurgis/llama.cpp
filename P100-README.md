# P100 quick reference (2x Tesla P100 on krk-lab)

Branch `p100-b13263` = upstream master at 0c3b20525 (tag b13263) + the shinbunbun P100 patch set
(01-30; 03, 04, 06, 08, 23, 24 and 25 dropped as superseded, 09, 22 and 28 deferred) + the philpax meta-backend
gist + local patches `p100x` 31-51. Measured on the box against a stock build of the same base (b12949;
b12974 is level with it on the Q6_K production line): Qwen3.8-27B UD-Q4_K_M tg 33.67 vs 23.19 t/s (1.45x),
pp2048 472 vs 465 t/s at `-ub 2048`; Gemma 4 31B UD-Q4_K_XL tg 29.7 vs 19.0 t/s (1.57x); MTP chat on the
production line 43-55 t/s (stock 30-41). b12974 brings Qwen4-35B-A3B support (#33626): brought up on
2026-12-04 (section 3a), perplexity equal to stock, tg128 +2.2% and MTP chat 14-22% faster than stock with
identical output. b13263 (2026-12-14) is level with b12974 on both production lines since patch 51
(2026-12-16), which undoes an upstream change that cost Qwen4 about 2% of MTP decode; production runs
`p100-b13263` since 2026-12-16. `p100-b12974` and `p100-b12949` are kept unchanged as fallbacks; b12949 cannot
load Qwen4.

Docs: `P100-PATCHES.md` (what every patch does, knobs, rebase recipe, test checklist),
`P100-OPTIMIZATION-PLAN.md` (measurements; section 0.1 machines and paths, section 7 the recommended
production configuration, section 5 the gotchas, roadmap "Deferred code items" for what is left).
`~/p100-opt/` on the server is agent scratch space and can be deleted; the repo holds everything.

## 1. Build production from this branch (one time)

```sh
cd /home/krk/llama.cpp
git status                                     # clean first; stash or commit anything local
git fetch origin p100-b13263:p100-b13263       # origin = github.com/sakaljurgis/llama.cpp (https)
git switch p100-b13263
mv build build-p100-b12974                     # keep the old binaries as a fallback
export PATH=/usr/local/cuda/bin:$PATH LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH
cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=60 -DGGML_CUDA_NCCL=ON -DLLAMA_OPENSSL=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release -j14
```

Same flags as `~/llama-build.txt` plus an explicit Release. cmake 3.22 needs the explicit arch 60
(no `native`). NCCL is required (`libnccl-dev` is installed). About 15-22 minutes at `-j14`.
Fallback at any time: `mv build build-p100-b13263 && mv build-p100-b12974 build`.

## 2. Smoke test before serving (5 minutes)

```sh
export CUDA_VISIBLE_DEVICES=GPU-caf732cd-6831-4ec5-61b0-2e6fc172b1ee,GPU-b86ac28c-57b4-7387-c86f-79fc17819a1a
export NCCL_P2P_LEVEL=SYS                      # as in ~/llama-serve.sh; without it pp512 drops ~6%
M=/mnt/hdd/gguf/models--unsloth--Qwen3.8-27B-GGUF/snapshots/4ca720788d1e01f1bff70c033e0d0028fd02e502/Qwen3.8-27B-UD-Q4_K_M.gguf
./build/bin/llama-bench -m $M -ngl 99 -sm tensor -fa on -p 512 -n 64 -r 2
GGML_A16K_CHECK=1 ./build/bin/llama-completion -m $M -p "Hello, who are you?" -n 64 -no-cnv \
    -ngl 99 -sm tensor -fa on -c 4096 --temp 0 -s 1
```

Expected: tg64 about 33.3 t/s and pp512 about 263 t/s (validation bench of b12949 on 2026-12-03: tg128 33.6, pp512 263.0; the b12949 production build gave tg64 33.40 and pp512 263.05; b12974 is level with b12949; the b13263 production build gave tg64 33.24 and pp512 264.27), sensible text, and no `a16k_check:` line on stderr (that line means a
non-finite matvec output). `llama-completion` needs `-c 4096` or it takes the 262k training context
and runs out of memory. The pp512 number here is at `-ub 512` and is not the production pp figure.
`NCCL_P2P_LEVEL=SYS` matters here: on 2026-10-06 the production build gave pp512 256.6 t/s with it and
241.3 without (tg64 32.1 either way), so a pp512 near 241 means the variable is missing, not a bad build.

## 3. Serve

Since 2026-12-04 (user's request) `~/llama-serve.sh` passes `--models-preset /home/krk/llama-models.ini` and keeps
only the flags shared by every model on its command line: `--split-mode tensor -ngl 99 -fa on -b 2048
--jinja --reasoning-format deepseek --no-mmproj-offload --load-mode dio`. Command-line flags override the presets, so
anything a model may change stays out of the script.
- The INI's `[*]` section holds the old shared values: `-c 145000`, `--cache-ram 16384`, q8_0 KV, `-ub 2048`,
  `--lazy-mode off`, and since 2026-12-21 `parallel = 1`. `--parallel 1` was on the script's command line until then,
  which made a per-model slot count impossible (old script: `~/llama-serve.sh.bak-2026-12-21`).
- Model sections hold the rest. Qwen3.8-27B gets the chat-template file and MTP; Qwen4-35B-A3B gets section 3a's
  values; Muse Glimmer 1.5 gets section 3b's.
- With `--parallel N`, `-c` is the total: each slot gets `c / N` (`n_ctx_slot` in the log). `--kv-unified` instead
  shares one pool of `c` between the slots (section 3a, "Two slots").
- MTP (`spec-type = draft-mtp`) only goes in sections of models with an MTP head (`blk.N.nextn.*`; on krk-lab
  Qwen3.8-27B and Qwen4-35B-A3B). On any other model the server fails to load ("failed to create MTP context").
- Section names are the router's model names (`LLAMA_CACHE=/mnt/hdd/gguf llama-cli --cache-list`, e.g.
  `unsloth/Qwen4-35B-A3B-GGUF:Q4_K_M`).
- Check a change without loading a model: start the script's command on another port and read each model's merged
  arguments from `GET /models` (`status.args`).
- Old script: `~/llama-serve.sh.bak-2026-12-04`.

The rest of this section describes the Qwen3.8 line as it was before. `~/llama-serve.sh` points at `/home/krk/llama.cpp/build/bin/llama`, which is the new build after
step 1, so nothing in it has to change for the update. As read on 2026-10-15 (edited by the user on
2026-10-07) it runs `llama serve` (router, `--models-dir`) with `NCCL_P2P_LEVEL=SYS --split-mode tensor
-fa on -b 2048 -ub 2048 -c 145000 --parallel 1 --cache-ram 16384 --jinja --chat-template-file
/mnt/hdd/gguf/chat_template.jinja --reasoning-format deepseek -ctk q8_0 -ctv q8_0 --spec-type draft-mtp
--draft-p-min 0` (since 2026-11-11 also `--load-mode dio`, see below), and the client requests Qwen3.8-27B UD-Q6_K. That is option A of plan section 7,
validated on this branch on 2026-10-15 (plan item C9):

- It works: a 139k-token chat plus near-exact prefix-hit follow-ups, no crash; greedy output matches
  stock with the stock-math switches of section 4 (checked again on b12949 with `llama-completion`,
  `llama-speculative-simple` and the server's MTP smoke, the last one with all four switches: SW3S, 2026-12-04;
  on b12974 with `llama-completion` and the MTP smoke);
  perplexity equals stock in every chunk (b12949 and b12974: 6.0869; b12212 since 19b: 6.0940; before that patch 19's
  summation order gave 6.0782).
  `-sm tensor` does take quantized KV (upstream #23792); older notes here said otherwise.
- It is at the memory wall: 15969 of 16269 MiB per card at peak at a 139.5k fill (b12949; b12212: 16187, b11682: 16181).
  Do not raise `-c` untested: on b12212 147500 still ran and 150000 loaded and then killed the server on its first
  request (b12949 frees 218 MiB per card, a larger `-c` has not been tried). Keep MTP width 3 (width 1 is slower).
- q8_0 KV costs nothing on prompt processing and 1% / 5% / 11% of MTP generation at depth 0 / 32k /
  100k against F16 KV, which on Q6_K fits only `-c 100000`. Q4_K_M with F16 KV at `-c 160000` is
  22-35% faster than option A and holds more context; the quality difference is the open item QL1.

Stale comment lines in the script: draft width 4 and `ngram-mod` were measured and rejected.
Do not add `-ctkd q8_0 -ctvd q8_0` (MTP draft KV in q8_0): on b11682 it loads with 482 MiB more per card
and kills the server on its first request at `-c 145000`.

What b13263 changes at the serving level: on the Qwen4 line upstream changed the numerics (perplexity
6.5656 -> 6.5768) and the MTP acceptance (192 prompts: 0.590 -> 0.559 greedy, 0.464 -> 0.445 sampled). Patch 51
undoes the larger part of the acceptance loss (0.578 and 0.458), so decode is level with b12974 (t/s 1.005 and
1.010, within the noise); the 27B line has identical output and speed (-0.4% with MTP). VRAM +12
MiB per card at the peak of the 186k line. Patch 23 is gone (upstream's GDN prologue fusion replaces it, but
does not fire under `-sm tensor`).
What b12974 changes at the serving level: nothing for this line. It adds Qwen4-35B-A3B (#33626), and
upstream's flat concat kernel replaces patch 04. On this line the outputs equal b12949's (greedy, perplexity,
MTP smoke), and the speed and the VRAM are the same. Without MTP, a prompt batch of 126-252 tokens is 0.25%
slower (plan item CW); the MTP line never hits that path.
What b12949 changes at the serving level: MTP no longer rolls the recurrent states back after a rejected
draft; the GDN replays the kept tokens instead (#31669), and the states are read and written in place
(#28841/#30139). The branch takes 218 MiB less per card than on b12212. The MTP line is 0.7% slower than on b12212, most likely because
the replay gathers its pending inputs with 4 launches per layer (plan item RG). The server's prompt cache and slot
scheduling moved to `server-slot-sched.cpp` (#32154); #33373 skips the re-verify on a checkpoint replay at
temperature 0. Checked on this line on b12949: the slot save/restore round trip (with the draft state), the
prompt-cache continuations against cold controls, a 139.5k fill, and `--load-mode dio`.
What b12212 changes at the serving level: context checkpoints are shared with the prompt cache
(#30137) instead of copied, and #30541 fixes the state copy sizes for quantized KV caches (this line's
q8_0 slot save/restore and prompt cache). Checked on this line on b12212: a slot save/restore round
trip (with the MTP draft state), two conversations that push each other through the prompt cache with
continuations equal to a cold control, and a 139.5k fill. #30137 also made fresh checkpoints slower,
and patch 47 takes that back: ~75 ms per follow-up on a line without MTP, only ~5 ms on this MTP line.
Patch 48 puts the large state buffers in huge pages. On this line a fresh checkpoint takes 53 ms
instead of 105, a follow-up 884 ms instead of 936, and a prompt-cache save 171 ms instead of 285.
This needs `--load-mode dio`. With the default mmap the 22 GB GGUF stays in the page cache, the
kernel then has few free 2 MiB blocks, and patch 48's guard falls back to 4 KiB pages (about
two thirds of the gain). Without the guard the kernel would compact memory synchronously, at up to 2 s per
request. The cost of dio: a cold start takes 87 s instead of 84, and a restart or router model
switch on the same day reads the file from disk again (~85 s) instead of the page cache (~8 s).
MTP chat is 0.3% slower than on b11682 (#31660 builds
the conv snapshots with 4 launches per layer).
What b11682 changes at the serving level: context checkpoints and the MTP draft state are stored in
slot save files (`--slot-save-path`; upstream #26004, #30574), checked with a save/restore round trip on
this line. What b11436 changed (P100-PATCHES.md, rebase sections): `preserve_reasoning` is on
by default (earlier turns' reasoning stays in the prompt; `--no-reasoning-preserve` for the old
behaviour); context checkpoints are kept until the list is full, so a long chat holds up to
`--ctx-checkpoints` (default 32) x 150 MB of host memory per slot, 5.6 GB measured; `--mmap`,
`--no-mmap`, `--mlock` and `-dio` no longer exist (`-lm/--load-mode`); the script uses `--load-mode dio`
(added 2026-11-11 for patch 48).

Optional, measured on 2026-11-12 and not in the script: `GLIBC_TUNABLES=glibc.malloc.hugetlb=1` in
front of the command (the router child inherits it) puts glibc's heap in huge pages. On this line with
dio: 23.448 -> 23.404 ms per token (-0.19%, 42.65 -> 42.73 t/s) and ~2.5 ms less per reply start, same
outputs and acceptance, 0 compaction stalls in 6 runs; it costs ~100 MiB host RAM and ~730 MiB of free
2 MiB blocks at load. It has no guard: if the RAM ever fills up (for example a return to mmap loading)
it compacts synchronously like unguarded huge pages do, and 1 of 8 runs got no gain at all because of
where glibc placed its chunks. Too small to notice; leave it out unless every 0.2% counts.

No GPU or host state changes are needed or useful: no power limit (tg draws ~155 W per card and is
flat down to a 175 W cap; only pp is clipped), persistence mode is a no-op on this host, stock
governor and C-states. Do not set compute mode EXCLUSIVE_PROCESS: the router runs one child per model.

## 3a. Qwen4-35B-A3B (UD-Q4_K_M), the line found on 2026-12-04

Plan items Q4B and KVC (`~/p100-opt/q4b/REPORT.md`, `p49/REPORT.md`, `kvc/REPORT.md` on krk-lab). Needs a build with
patch 49: without it `-sm tensor` with MTP aborts at the second request. Model: `-m` on the `-00001-of-00002.gguf` of
the `UD-Q4_K_M` folder (router name `unsloth/Qwen4-35B-A3B-GGUF:Q4_K_M`); the second file (the 11.5 GB engram table)
is picked up automatically. In `~/llama-models.ini` since 2026-12-04:

```
-sm tensor -ngl 99 -fa on -b 2048 -ub 1024 -c 186368 -ctk q8_0 -ctv q8_0 --parallel 1 --jinja
--reasoning-format deepseek --spec-type draft-mtp --draft-p-min 0 --load-mode dio --lazy-mode off --cache-ram 8192
--temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0
```

- Context (KVC): at 186368 the line held a 171549-token fill (92%) at 393 t/s. The needle at 10% depth was
  exact. Follow-ups and a RAM-cache restore were OK. MTP decode at 172k depth: 37.9 t/s. Peak 15839 MiB per card,
  430 MiB free. MemAvailable 17.8 GB after load and 13.4 GB at the lowest, with the 3.2 GB full-context state cached.
- Alternatives, verified:
  - F16 KV at `-ub 1024`: `-c 153600`, peak 15949 MiB, 320 free.
  - F16 at `-ub 2048`: about 105k.
- `-ub 1024` costs 4.2% prompt speed against 2048 (pp16384 1002 vs 1046 t/s). It halves the compute buffers, and the
  CUDA pool grows ~280 MiB at the first long prompt instead of ~525. `-ub 512` costs 13.8%.
- q8_0 against F16:
  - Prompt speed is equal; MTP decode is 1-4% slower at the same depth.
  - Quality was not measurably different. Needles at 25/50/90% of 90k: 3/3 for both. A 5-fact needle prompt:
    the same wrong answer for both. A long-document answer: equivalent.
  - Per-token forced NLL at 4-88k depth: −0.1% (−3.0..+2.8) at equal `-ub`. Changing only `-ub` on F16 moves it by
    as much, so this metric cannot separate them.
  - The MTP draft KV stays F16: no `-ctkd`.
- Each 1k tokens of context costs about 19 MiB per card with q8_0 and 23 with F16 at `-ub 1024`. That is about twice
  what `llama-fit-params` reports: the indexer K cache is copied to both cards, the compute buffers grow with
  context, and q8_0 adds an F16 conversion buffer.

- `--lazy-mode off` stays (plan item NVM, `~/p100-opt/nvm/REPORT.md`). The default (`auto`) leaves tensors over
  4 GiB on disk and reads their rows on demand: for the engram table that is ~25 random 4 KiB reads from the NVMe per
  generated token. Outputs are identical (27 of 27 md5s), it gives ~11 GB of host RAM back and the start takes 17 s
  instead of 29, but decode is 7-10% slower on text whose table rows are not cached yet, which is most new text. With
  `dio` and lazy off the table is loaded into RAM once (10986.57 MiB CPU buffer) and the disk is not read while
  generating.
  - If RAM is ever short: `lazy-mode = auto` in the Qwen4 preset section, with `--load-mode dio` kept. This works
    although the help says lazy mode needs mmap.
  - Not mmap + lazy auto: the page cache then keeps split 1 (22.5 GB never read again) and pushes the table out, so
    repeated text goes cold again. Patch 48 also loses its huge pages: fresh checkpoint +15%, follow-up +7%,
    prompt-cache save +26%.
  - `-ot per_layer_token_embd=CPU` is not needed (the table already goes to the CPU), and neither is a chat-template
    file (the GGUF's own works; `enable_thinking` is the kwarg).
- Host RAM: `--cache-ram 8192`, not 16384, because the table and the process take ~12.3 GB of the 31. The cache
  holds one full-context state plus small ones. The worst case (8 GiB cache plus 32 checkpoints of 70 MiB) leaves
  ~7.4 GB free.
- Prompt-cache reuse on this hybrid model happens only at the stored checkpoints: the prompt start, end − 2048,
  and the end. Two prompts that differ in the middle are reprocessed from the start.
- Speed: a 22k-token prompt at 856 t/s, MTP chat 45-89 t/s depending on the request; without MTP tg 46 t/s.
  `--spec-draft-n-max 2` gave the same text and +10% on average (6 of 7 requests faster); not yet tested with a fill
  (plan item NM2). These MTP numbers are for the original MTP head; the 2026-12-07 head (below) decodes the q4client
  set 14% faster (54-100 t/s).
- Fallback without patch 49: `-sm layer -ts 23,19` with MTP (prompt 578 t/s, MTP decode ~10% slower) or
  `-sm tensor` without MTP.
- A cold start reads ~36 GB from `/mnt/hdd`, an NVMe since 2026-12-10 (plan item NVM): 29.1 s to ready with `dio`
  (~2.5 minutes on the old SATA SSD), first token 0.6 s. The table goes into host RAM at only ~1.0 GB/s, against
  3.2 GB/s raw (plan item TBL). Keep `--load-mode dio`: mmap with lazy off thrashes here, because the files are 35 GB
  and the host has 31 GB. Cold starts read up to 52 GB, and the first request re-reads the table (first token 2.2-2.9 s).
- Model files change only on purpose (plan item HFU). The router starts each model with `--hf-repo`, which checks
  Hugging Face on every load, so `~/llama-serve.sh` sets `LLAMA_ARG_OFFLINE=1` since 2026-12-10 (the router's children
  inherit it). To update a model: `LLAMA_CACHE=/mnt/hdd/gguf llama download -hf <repo>:<quant>`, then validate.
- Production Qwen4 uses unsloth's update of 2026-12-07 (snapshot 3260a77d, split 1 sha256 d37d1909...; split 2 and
  the mmproj unchanged). Only the MTP block changed (`blk.40`, 30 of 911 tensors, 0.59 GB; metadata identical). On
  the production line: temp-0 and seeded outputs identical (q4client 7/7), draft acceptance 0.433 -> 0.545, MTP decode
  60.6 -> 69.2 t/s (+14.3%). The old snapshot 85a51187 was deleted from the cache on 2026-12-10 (Hugging Face still
  has it under that commit).
- UD-Q4_K_XL is on disk as an option (plan item Q4Q, `~/p100-opt/q4q/REPORT.md`, 2026-12-11). It is in
  `~/llama-models.ini` as `unsloth/Qwen4-35B-A3B-GGUF:Q4_K_XL`: the line above with `-c 157696`, verified with a 145k
  fill (432 MiB free per card). It is not better than Q4_K_M: MTP decode 3.6% slower (draft acceptance 0.517 against
  0.545 with the same MTP head), wikitext perplexity 0.19% higher, equal speed without MTP, and 15% less context.
  Q4_K_M stays the production model. Split 2 of both quants is the same IQ4_NL table file, stored once.
- Tool calls (plan item TC, `~/p100-opt/tc/REPORT.md`): the GGUF's own template is fine for a coding harness with
  OpenAI-style tools and `tool_choice` auto or absent.
  - llama.cpp detects it as the Qwen3-Coder XML format; the user's Qwen3.8 template file uses the same parser.
  - 447 requests: 0 parse or server errors, in every mode:
    - arguments sent back as JSON strings;
    - parallel calls, typed arguments, code arguments (byte-exact);
    - streaming and not, thinking on and off;
    - a 6-tool agent loop over a 27k-token tool result: 5/5 runs finished correctly.
  - Qwen4 is 2-7x faster per agent turn than Qwen3.8.
  - Known limits:
    1. Qwen4 drops the final newline of files it writes through a tool (the model, not the parser; Qwen3.8 keeps
       it): have the harness's `write_file` append `\n`.
    2. `tool_choice` `"required"`, a named function, and `"none"` are broken in `common/parsers/qwen3-coder.cpp`. Use
       auto; leave `tools` out instead of `"none"`; send only the one tool instead of naming it.
    3. A value line that is exactly `</parameter>` cannot be passed (the format's delimiter; Qwen3.8 too).
- Two slots (plan item PAR, 2026-12-21, `~/p100-opt/q4par/REPORT.md`; measured, NOT in the INI, the user decides):
  - Maximum: `c = 204800` with `parallel = 2`, 2 x 102400. Both slots filled at once to 93-95k tokens with a needle at
    10%: peak 15801 MiB per card (468 free; the 1-slot line has 430), both needles exact, follow-ups and a RAM-cache
    restore OK, 0 errors, MemAvailable 12.0 GB at the lowest.
  - Load memory per card: 1 x 186368 15549 MiB; 2 x 93184 15219; 2 x 106496 15657; 2 x 114688 15927 (~16.5 MiB per 1k
    tokens of total context). MTP works with 2 slots under `-sm tensor`, same draft acceptance per request.
  - `--kv-unified` (one pool of `c` shared by both slots, either slot can use all of it) at 186368: 15807 MiB after
    load, 258 more than one slot, so about 170k with the same margin (estimate, not loaded). When the pool is full,
    the server first moves idle slots to the RAM cache (`--cache-idle-slots`, default on); if both slots are active,
    it halves the batch down to 1 and then fails both requests with "Context size has been exceeded." and clears
    them (`server-context.cpp:4785-4831`). Not tested further.
  - Without MTP (only `spec-type` and `draft-p-min` removed, `NOMTP=1` in the scripts): the MTP draft context (its own
    KV for `c` tokens and its compute buffers) takes ~1380 MiB per card (1 x 186368: 14169 MiB after load against
    15549), so the maximum grows to `c = 286720` with 1 slot or `c = 307200` with 2 slots (2 x 153600):
    - 1 x 286720: filled to 263832 tokens (92%) at 333 t/s (13.3 min), needle exact, follow-ups and a RAM-cache
      restore OK, peak 15645 MiB per card (624 free), MemAvailable 13.0 GB at the lowest, 0 errors. Decode at 264k
      depth 20.9 t/s.
    - 2 x 153600: both slots filled at once (141896 and 139103 tokens) in 9.6 min, ~485 t/s together (each slot is
      only 140k deep, so this is faster than one 280k prompt), both needles exact, follow-ups and RAM-cache restore OK,
      peak 15645 MiB (624 free), MemAvailable 12.1 GB at the lowest, 0 errors. Two decodes at once at 140k depth
      ~17.7 t/s each.
    - Load per card: 1 slot 186368 14169 MiB, 262144 15181, 286720 15505, 294912 15615 (13.4 MiB per 1k tokens);
      2 slots 204800 14245, 262144 14953, 307200 15507, 315392 15609 (12.4 MiB per 1k). The fills peaked 140 MiB above
      the after-load figure (the MTP line: ~290), so with the production margin (430 free) about 300k with 1 slot or
      2 x 157k with 2 slots would fit: estimate, not filled.
  - Speed, same binary and flags (`bench2.py`, temp 0, 512-token answers). MTP line at 1 x 186368 and 2 x 102400,
    the line without MTP at its maxima 1 x 286720 and 2 x 153600:

| | MTP, 1 slot | MTP, 2 slots | no MTP, 1 slot | no MTP, 2 slots |
|---|---|---|---|---|
| longest conversation (verified) | 186368 | 102400 | 286720 | 153600 |
| decode, one request at a time (4 prompts) | 69.2 t/s | 69.6 t/s | 44.4 t/s | 46.1 t/s |
| decode at 32k depth, one request | 61.9 t/s | 62.1 t/s | 43.4 t/s | 44.5 t/s |
| 32k prompt, alone | 805 t/s | 802 t/s | 885 t/s | 884 t/s |
| two decodes at once | - | 48.5 t/s per stream, 84.7 total (x1.22) | - | 44.1 t/s per stream, 84.2 total (x1.83) |
| two decodes at 32k depth at once | - | 40.4 t/s per stream, 69.1 total (x1.12) | - | 35.1 t/s per stream, 64.1 total (x1.44) |
| two 32k prompts at once | - | 795 t/s total (no gain; mostly one after the other) | - | 876 t/s total (no gain) |
| decode while the other slot reads a 32k prompt | - | 10.5 t/s over 512 tokens (1-3 t/s while the prompt runs) | - | 10.8 t/s over 512 tokens |

  - So a second slot costs nothing when it is idle, and two concurrent streams give only 12-22% more in total with
    MTP: each MTP verify already batches 4 tokens, and 2 x 4 tokens read more experts (draft acceptance 0.494 against
    0.514). Without MTP the Q4P batched-bench gave x1.94 at 2 streams. Prompts do not gain at all: prompt processing
    already fills the GPUs. While one slot reads a long prompt, the other slot's decode almost stops.
  - Without MTP, two streams give x1.83 in total (x1.44 at 32k depth), but they only reach the MTP line's total (84 t/s)
    and one stream is 35% slower. Prompts are ~10% faster without MTP (the MTP head also reads every prompt). So MTP
    off buys context (+54% with 1 slot, +50% per slot with 2), not speed.

## 3b. Muse Glimmer 1.5 30B (UD-Q4_K_XL), text only, 2026-12-21; DFlash drafter 2026-12-28

Plan items MGL (`~/p100-opt/mgl/` on krk-lab) and DFL (`~/p100-opt/dfl/`). The user downloaded
`unsloth/Muse-Glimmer-1.5-30B-GGUF:Q4_K_XL` (snapshot 3fd47b68): a 28B dense model, 15.7 GB, arch `muse-glimmer`,
tokenizer `inkling2`, 52 layers, of which 13 (every 4th) use full attention and 39 a 2048-token sliding window, 2 KV
heads of 128, trained context 1M. The snapshot also has a 1.7 GB mmproj (vision) and unsloth's DFlash drafter. In
`~/llama-models.ini` since 2026-12-28 (one slot, tuned for speed on the user's request; 3 x 256k without the drafter
from 2026-12-21):

```
[unsloth/Muse-Glimmer-1.5-30B-GGUF:Q4_K_XL]
mmproj-auto = 0
c = 786432
parallel = 1
ubatch-size = 1024
spec-type = draft-dflash
spec-draft-n-max = 3
spec-draft-n-ubatch = 512
```

- Why `mmproj-auto = 0`: the router loads the snapshot's mmproj by itself, and its projector type
  `muse-glimmer-1.5` does not exist on b13263 (only Glimmer 1.0's `muse-glimmer`). The child exits with
  `unknown projector type: muse-glimmer-1.5`. The text model is fine.
  - Upstream added it in #35153 (b4db4ebf8, tag b13489), with fixes #35170 (b13509) and #35195 (b13514, BF16
    accumulation in the vision graph; not tried on Pascal).
  - The commits do not cherry-pick onto b13263: 6 earlier upstream mtmd commits are missing, so `mtmd-model.cpp`
    and `mtmd-subcontext.cpp` conflict. No P100 patch touches `tools/mtmd`.
  - Vision comes with the next rebase (b13514 or later). Then remove `mmproj-auto = 0`.
- No MTP: the GGUF has no MTP tensors (731 = 52 x 14 + 3) and llama.cpp has no MTP for this arch (master too).
- DFlash drafter (DFL, 2026-12-28): `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` (1.9 GB, repo root; `llama download -hf
  unsloth/Muse-Glimmer-1.5-30B-GGUF:Q4_K_XL --dflash` gets it, and `-hf` with `spec-type = draft-dflash` finds it in
  the cache). It is a DFlash2 draft: 2.8B, 5 layers, block 16, 2048-token window, reads target layers 2, 14, 26, 38,
  50, and uses the target's embeddings and LM head. The Q8_0 in `dflash/` is downloaded too but slower (50.95 against
  52.15 t/s, same acceptance).
  - Needs patch 52: under `-sm tensor` the draft aborts at load otherwise (plan gotcha 53). 52 keeps the LM head whole
    on both cards when a DFlash draft runs with `-sm tensor`: +361 MiB per card, -3.2% decode by itself.
  - `-sm layer` is no way around it: Muse aborts there even without a draft (plan gotcha 54, fixed upstream).
  - Decode (greedy, 8 prompts x 768 tokens, one slot): 39.1 t/s without the drafter; n_max 2 / 3 / 4 / 5 / 7 / 15 =
    48.6 / 52.2 / 50.4 / 50.4 / 39.9 / 23.4 t/s (acceptance 0.72 / 0.63 / 0.55 / 0.49 / 0.40 / 0.22). A verify of 8
    rows costs much more on the P100, so n_max 3 it is. Sampled: 47.9 against 39.1 t/s. `--spec-draft-p-min 0.5`
    does not help (45.5 t/s at n_max 5).
  - One slot of 768k, at 30k depth: prompt 371 t/s and decode 49.0 t/s (33.4 without the drafter, prompt 394). A
    324789-token prompt: 172 t/s over the whole prompt (31 min), then decode 35.5 t/s at that depth, peak 15.6 GB per
    card, as at 30k (no needle test).
  - Several slots: one request at a time gains as above, but 3 concurrent requests total 56.2 t/s against 71.5 without
    the drafter (-21%), and 2 x 384k at ub 2048 peaks at 16.0 GB per card. There is no switch that stops drafting
    while other slots are busy.
  - The text at temperature 0 differs from the text without the drafter after 176-2038 characters (the verify of
    several rows rounds differently from a single row), the answers checked were right.
  - `--spec-draft-n-ubatch 512` cuts the draft's compute buffer from 1861 to 465 MiB per card at no cost (1024: 355
    against 360 t/s prompt). `LLAMA_DFLASH_DEV=0` (host copies of the target features) saves 260 MiB per card and
    decodes the same, but long prompts are 3% slower (360 against 371 t/s); the default stays.
- Memory per card after load and a short request (production flags, q8_0 KV; no deep fill):

| slots x context | ub 2048 | ub 1024 | ub 512 |
|---|---|---|---|
| 1 x 145k | 9.3 GB | | |
| 1 x 256k / 512k / 768k | 10.3 / 12.3 / 14.5 GB | 1 x 768k: 12.8 GB | |
| 1 x 1M | out of memory | 14.4 GB (14.5 after a 34k prompt) | 13.3 GB |
| 2 x 256k | 11.3 GB | | |
| 3 x 256k (production until 2026-12-28) | 12.5 GB | 11.8 GB | |
| with the DFlash drafter: 1 x 768k (production) | out of memory | 15.0 GB, 15.6 GB peak at 30k | |
| with the DFlash drafter: 1 x 1M | | out of memory | 15.2 GB with `LLAMA_DFLASH_DEV=0`, prompt 208 t/s at 30k |
| with the DFlash drafter: 2 x 384k / 3 x 256k | 15.2 / 14.7 GB, peak 16.0 / 15.5 | 2 x 384k: 14.2 GB, peak 14.9 | |

  The slots cost less than one large context because each slot's KQ mask spans only its own `c / N`.
  The drafter adds about 2.3 GB per card (1 x 768k: 12.6 -> 15.0 GB): its weights 1.16 GB, its compute buffer
  0.47 GB (draft ubatch 512), the mirrored LM head 0.36 GB, the target feature buffer 0.26 GB, its KV 0.03 GB.
- Speed: one stream decodes 39 t/s at depth 0 and 32.9 t/s at 34k; a 34k prompt at 388 t/s (1 x 1M, ub 1024).
  Three requests at once: 21-28 t/s per stream, 67-75 t/s in total, against 38 t/s one after the other.
  Concurrent temp-0 texts read fine but differ from the one-at-a-time texts after 600-1800 characters (batch
  numerics, run to run). Through the router: 3 x 262144 slots, 3 concurrent requests answered correctly.
- With `--parallel` above 1 each load logs `gguf_init_from_file: failed to open GGUF file ''`: the server's
  encoder-decoder probe reads the `-hf` model path before it is resolved. Harmless, fixed upstream by #34879 (after
  b13263).
- Open: the new model checklist (section 4) has not been run for this model.

## 4. New model checklist

Before serving a GGUF the branch has not run (plan gotcha 31): run the `GGML_A16K_CHECK=1` sample from
step 2 with that model (`--jinja` instead of `-no-cnv` for chat models with a strict template), then
compare a greedy chat reply against the same command with `GGML_CUDA_DISABLE_MMVQ_F16_K=1
GGML_CUDA_FATTN_TILE_LEGACY=1 GGML_CUDA_GDN_COLS_PER_WARP=4 GGML_CUDA_MMVQ_MAX_COLS_SM60=8
GGML_CUDA_MMVF_PASCAL_LEGACY=1` (stock math; since 19b without `GGML_CUDA_DISABLE_FUSE_PRE_ADD=1`; the fourth switch
since 2026-12-04, because a short chat prompt is a batch of 9-64 tokens, which patch 35 runs on chunked MMVQ where
stock dequantizes for cuBLAS; the fifth since the same day, for patch 05's F32 matmuls of 4-8 columns, which a MoE
router meets in MTP verify and in the server's 4-token prompt tail). The two replies should read the same; byte-identical is not required (F16 accumulation). If
anything looks off, serve with that variable set (costs ~8% tg) and note it.

## 5. Kill switches worth knowing (full table in P100-PATCHES.md, "Runtime knobs")

| symptom | set |
|---|---|
| garbage or nan output on a model | `GGML_CUDA_DISABLE_MMVQ_F16_K=1` (HFMA2 K-quant matvec off, exact int8 path) |
| attention wrong at long context | `GGML_CUDA_FATTN_TILE_LEGACY=1` (patches 36/38 off) |
| follow-up requests misbehave | `LLAMA_SERVER_CKPT_LEGACY=1`, `LLAMA_SERVER_CKPT_SAVE_LEGACY=1` (patches 31/37 off), `LLAMA_STATE_THP=0 LLAMA_STATE_PREFAULT=1` (patch 48 off, back to 47), `LLAMA_STATE_PREFAULT=0` (no prefault at all) |
| abort inside cuBLAS on a wide batch | `GGML_CUDA_CUBLAS_CHUNK_MB=0` (patch 44 off) or a smaller value |
| norm or delta-net (qwen35) suspicion at decode | `GGML_CUDA_PRE_ADD_SCALAR=1` (19's float4 pre-add off, formerly 19b), `GGML_CUDA_NORM_GRID_LOOP=1`, `GGML_CUDA_GDN_COLS_PER_WARP=4` (patch 46 off) |
| sampler oddities with grammars or tools | `LLAMA_SAMPLER_PREFILTER=0` |
| any fusion suspicion | `GGML_CUDA_DISABLE_FUSION=1` (all CUDA fusion rules, upstream and patched) |
| the meta-backend assert returns | `LLAMA_GRAPH_REUSE_DISABLE=1` (escape hatch only: -27% tg) |
| MoE output differs from stock at small batches | `GGML_CUDA_MMVF_PASCAL_LEGACY=1` (patch 05 off, via 50) |
| Qwen4 draft acceptance differs from stock | `LLAMA_QWEN4_MTP_HNORM_FULL=1` (patch 51 off; changes the drafts, not the text) |
| a DFlash draft model costs too much memory under `-sm tensor` | `LLAMA_SM_TENSOR_MIRROR_OUTPUT=0` turns patch 52 off, but DFlash2 drafts then abort at load (plan gotcha 53) |

## 6. Updating to a newer upstream

`P100-PATCHES.md`, "Updating to a new upstream": the branch is a linear series, so it is one
`git rebase` onto the new master, then the test checklist there. Rebase patches 17/19/40/42 as a
group (one kernel); 23 sits in `ggml_cuda_try_fuse` (in `fusion.cu` since b12949), which upstream reworks now and then. After
every rebase check the `launch_fattn` call of patch 36 against upstream's parameter list (b11436 added
`use_sparse` in front of `warp_size` and a clean merge compiled into a wrong call), and run
`test-llama-archs` several times (patch 45's bug crashed only some runs). Clean merges can still be
wrong: on b11682 patch 24's state gather merged clean onto a GDN kernel with a new column layout and
read the wrong rows, so read the patched GDN and norm kernels against upstream's changes. On b12212
#29720 rewrote `rms_norm_f32` (a float4 path next to the scalar one), and #30137 made checkpoints shared
`shared_ptr<const ...>`: patch 31/37 hunks merged clean and did not compile, so read `create_checkpoint`
against the checkpoint type after every rebase. On b12949 #33087 moved all CUDA fusion rules into
`fusion.cu` (hunks of 18-27 that merge clean into `ggml-cuda.cu` are dead code), #32135 templated
`rms_norm_f32` on the data type, #28841/#30139 read the recurrent states in place (24/25 dropped), and
#32983 added a single-device split axis to the meta backend whose new lookups broke the gist's grep
rule: run that grep after every rebase. Measure the MTP production line, not only llama-bench: on b12949
patch 46's one-column GDN was faster at tg and 0.9% slower inside upstream's new MTP replay loop. On
b12974 #33389 added upstream's own flat concat kernel and patch 04 was dropped: when upstream adds what a
patch does, compare the bounds too (upstream stops at ne0 128, 04 went to 255).

## 7. What is left

Next: the re-plan for Qwen4-35B-A3B (plan item Q4P) from the census of 2026-12-04: per MTP step and card the dense
Q8_0 matvec at 4 columns takes 27%, the MoE matvecs ~23%, the draft head's 1-column LM head 6%, and the host and
launch time ~20% (about 3100 launches per step); census and NM2 used the original MTP head, so re-measure both with the 2026-12-07 head. Also open: `--spec-draft-n-max 2` with a fill (plan item NM2).
Small: CW (patch 04's bound), TBL (Qwen4 table load speed). Parked: QL1 (plan
"Final" table), answer quality of option A against C (both with MTP, coding through an agent harness);
it decides between the options of plan section 7.

Plan roadmap "Deferred code items": D4 (0.4%), the delta-net conv chain (smaller since b12949), F9
(unverified), from b12949 the MTP replay gathers (RG, up to ~1% MTP), the Q3_K matvec at 2-8 columns and a background prefault of the next checkpoint buffer (THP3, ~23 ms per
fresh checkpoint on top of patch 48), and the Tier 3 research items (C7 is now quantized-KV attention speed only). Everything above 1% that remains sits inside the matvec
kernels and NCCL. Rejected with numbers so nobody repeats them: B2, E7, E8, G2/G3, F5, C3, C4.
