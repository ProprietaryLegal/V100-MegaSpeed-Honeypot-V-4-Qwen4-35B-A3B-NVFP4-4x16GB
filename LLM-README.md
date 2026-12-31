# For an agent that works on this build

This is about the package on 1CatRT. With NVLink the build runs on [our own engine](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-Engine), whose [docs/qwen4.md](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-Engine/blob/main/docs/qwen4.md) explains this model.

The engine is in `engine/`, 1CatRT with our changes on top. The first commit of this repository is 1CatRT as published, so `git diff $(git rev-list --max-parents=0 HEAD) HEAD -- engine` shows all that we changed. Upstream's own rules for the code are in `engine/AGENTS.md` and `engine/docs/contributing/`.

## The model in one paragraph

Hidden size 2,048, 40 layers: 30 with a state mixer (GDN) and 10 with sparse attention, each with 256 experts of which 8 work on a token, in NVFP4. The residual has four streams, mixed at every half layer (hyper-connections). A table of word groups (20.5 GB) stays in the computer's memory; every token looks its rows up there. The DFlash 2 drafter proposes up to seven words a round and sees the last 2,048 tokens. Tensor parallel over four cards; attention history is 8-bit and each page of it lies on one card of a pair (DCP).

## Where a switch is read and what it reaches

Paths are under `engine/crates/` and `engine/csrc/`. Every switch takes `1` or `0`; anything else stops the start with a sentence. The full name is `ONECAT_Q4_<name>`. A switch that cannot work in the present layout leaves 1Cat's path in place and says `inactive` in the log, with the reason. `COPY_DRAFTS`, `SPLIT_TOPK`, `DCP_TILES` and `JOIN_STEP` write `ONECAT_Q4_<name>=1` there when they work: look for it before you believe a measurement.

| Switch | Read in | Kernel | Test in `sm70/tests/` |
|---|---|---|---|
| `STEP_ROPE` | `onecat-plan/src/step_rope.rs`, `onecat-models/src/qwen4_moe/step_rope.rs` | `core/kernels/attention/rope_kv.cu`, `qsa_prep.cu` | `test_rope_step_rows`, `test_qsa_fused_prep_index` |
| `COPY_SCATTER`, `COPY_PATH` (off) | `onecat-plan/src/q4_links.rs`, `qwen4_moe/links.rs` | `core/comm/nvlink_copy_allreduce.cu` | `sim_copy_scatter.sh` (no card), `test_q4_links` |
| `HC_M8` | the same | `sm70/kernels/norm_quant/hc_pack.cu`, `hc_m8_weights.hpp` | `test_hc_m8_weights` (no card), `test_q4_hc_in_place` |
| `HC_TILES`, needs `HC_M8` | the same | `sm70/kernels/norm_quant/hc_tiles.cuh` | `test_hc_tiles` (no card), `test_hc_tiles_card` with recorded inputs (not included) |
| `HOST_SUM`, `HOST_SUM_LONG` (0; unset it follows `HOST_SUM`) | the same | `core/comm/host_sum.cpp`, `nvlink_host_sum.cu` | `test_host_sum_cpu` (no card), `run_q4_host_sum.sh` with recorded inputs (not included) |
| `COPY_DRAFTS`; `COPY_WIDE` (off, unfinished; not together with `--hicache-gb`) | `onecat-plan/src/q4_sampling.rs`, the rule in `onecat-engine/src/scheduler/chat_copy.rs` | none of its own; `qwen4_moe/copy_drafts.rs` puts the words in | `cargo test -p onecat-engine copy_drafts` |
| `SPLIT_TOPK`, `COUPLED_DRAFTS` (off) | `onecat-plan/src/q4_sampling.rs` | `core/kernels/spec_decode/local_topk_fp16.cu`, `sm70/kernels/norm_quant/spec_candidate_selector.cu` | `test_q4_split_topk`, `test_q4_selector_cdf` |
| `DCP_TILES` | `qwen4_moe/small_programs.rs` | `sm70/kernels/attention/dcp_query_tiles.cuh` | `test_q4_dcp_layout` (no card), `test_q4_tiles --check` |
| `JOIN_STEP`, needs `STEP_ROPE` | `qwen4_moe/small_programs.rs` | `core/kernels/attention/step_slots.cuh`, `rope_kv.cu` | `test_q4_layer_programs --join` with a pack |
| `SLIM_HC`, `SLIM_W13`, `SLIM_GDN` (off), `HC_OVERLAP` (off) | `qwen4_moe/small_programs.rs` | `sm70/kernels/norm_quant/hc_1hop_tp4_slim.cu`, `sm70/kernels/moe/skinny_moe_nvfp4.cu`, `core/kernels/ssm/gdn_verify.cu` | `test_q4_layer_programs` |

The split by layers (`LAYOUT=layers` in the scripts, `--pp 4 --tp 1` with a pack of its own) lies in the files named `pp4*` and `qwen4_pp*` of `onecat-cli`, `onecat-engine`, `onecat-models`, `onecat-serve`, `onecat-plan` and `onecat-weights`. Its switches are `PP_SERVER`, `PP_CHUNKS`, `PP_PREFIX` and `PP_ORDERED`, set in `config/switches-layers`. Of the switches in the table above only `STEP_ROPE` and `SLIM_W13` reach it, and they are not tested there; `scripts/start.sh` refuses the others. `ROUND_CLOCK`, `READ_CLOCK`, `READ_BARE` and `RECORD_SCORES` measure and are off.

## Rules that cost us something

- **The planner and the engine count memory from the same function.** A buffer that only the engine knows makes the start fail on a 16 GB card, or worse, the first long prompt. The sizes of the two ways without NVLink stand in `onecat-plan/src/q4_links.rs`.
- **All cards must choose the same path.** The residual is kept on every card; two cards that round differently drift apart. The choice is made once in the plan and handed to the ranks.
- **Greedy answers are not repeatable word for word**, already in 1CatRT: the scheduler changes the number of guesses with the clock, rows are grouped otherwise and the sums end in other last bits. To compare two engines, start both with `--no-spec-dynamic` (always seven guesses), or compare bytes in a kernel test.
- **Above about 2,000 tokens even one card does not repeat its bytes.** 1CatRT's sparse attention takes the chosen pages in an order that racing atomics set, so the last bit of a sum changes from run to run. Judge an exact change on shorter questions. `PP_ORDERED` sorts them in the split by layers; with four cards on every layer 1CatRT sorts them itself.
- **After a start the word table is still being read into memory.** Until it is locked a round takes up to 1.3 ms longer. Wait before you measure.
- **A part that is faster alone may not show in the server.** `SLIM_HC` saves its microseconds in a replay and nothing that we could see in a round. Measure pairs of starts, old and new in turn.
- **Copied guesses need the rule by distance.** Copying from nearby text as well cost up to 23 % in tables and JSON, where the drafter is better.

## Tests

`scripts/test.sh` runs the engine's Rust tests and the tests on the processor, without a card. `scripts/test.sh --cards` runs the kernel tests that need no model, on idle cards.
