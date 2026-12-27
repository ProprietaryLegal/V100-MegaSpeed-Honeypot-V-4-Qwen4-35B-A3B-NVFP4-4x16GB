# What we changed in the engine, and what it gained

The base is [1CatRT](https://github.com/1CatAI/1CatRT) at `dda0dd0ef4`, 34 commits after v2.1.0, which already runs this model well. Everything below lies in `engine/` on top of it; `git diff` between the first two commits of this repository shows it whole. Each change with a name in capitals is a switch, `ONECAT_Q4_<name>`, and off by default. [config/switches](../config/switches) turns on the ones that the measured server uses.

A round is one step of writing: up to seven guesses and their check. A row is one token in a step, so a full round has eight rows and a chunk of a prompt 4,096. Times for parts come from replays on the cards, old and new in turn in one process. "Server" means whole servers, started twice with the change and twice without, on the same sixteen questions.

**What stays the same.** The kernels return the same bytes as the paths they replace, and most of their tests can also break the new path on purpose and must then fail. `HC_M8` returns the bytes of 1Cat's fast packed form, which adds in another order than the slower form that 1Cat takes on 16 GB cards. In the server the three switches of the first line below gave the same words in 16 of 16 questions, and the five of the second line in 16 of 16. Copied guesses pass the same check as the drafter's, so they change the speed and not the law of the answer.

## The whole server

| | Before, ms a round | After | Shorter by |
|---|---:|---:|---:|
| With NVLink: `SPLIT_TOPK`, `DCP_TILES`, `JOIN_STEP` | 5.30 to 5.76 | **4.97 to 5.39** | 6 % |
| Through the computer's memory: the same three, `HOST_SUM`, `HC_TILES` | 12.84 to 13.33 | **11.53 to 12.26** | 9 % |

Both rows are for four cards on every layer. Seven guesses in every round, greedy and at temperature 1. "Before" already has the other changes on this page. By default 1CatRT's scheduler changes the number of guesses with the load, and it took three in 4,706 of 7,476 rounds; `DCP_TILES`, `JOIN_STEP` and `HC_TILES` serve full rounds only. So with NVLink the whole server is no faster than 1CatRT v2.1.0 on ordinary text, as the [README](../README.md#writing-in-one-chat) shows. We keep that default: seven in every round (`--no-spec-dynamic`) write 3.4 % more in a single chat with NVLink, but 502 tokens a second in place of 719 with two chats, and through the computer's memory the changing number writes 14.6 % more.

## Room for chats

| Change | What it does | Measured | Where |
|---|---|---|---|
| Shared word table, 1CatRT's own; the option for this model is [#2252](https://github.com/1CatAI/1CatRT/pull/2252) by pcie16 | Each card holds a quarter of the word embeddings instead of all of them. `scripts/model.sh` packs the model that way (`--shard-embed`). | Weights a card 8,063 → 7,336 MiB | `onecat-weights`, `qwen4_moe` |
| Buffers of the right size (no switch) | The model's file names no `intermediate_size`, and two buffers got 4,352 columns where 128 are used. Pair exchanges had room for four cards. The drafter's copy of the output head was never read. | 99 + 163 MiB a card | `onecat-plan/src/head_copies.rs` |
| `STEP_ROPE` | The position tables for 262,144 tokens are gone; every step computes its own rows, with the same bits. | 186 MiB a card | `onecat-plan/src/step_rope.rs`, `core/kernels/attention/rope_kv.cu` |

Together, on four 16 GB cards: 1,028,016 → 1,238,320 tokens of chat with NVLink, and 1,082,576 → 1,321,808 without it when all four cards work on every layer.

## Without NVLink: the layers split over the cards

Each card holds 8 to 11 of the 40 layers (`--pp 4`), and what it computed goes to the next one through the computer's memory. In a step that happens three times, where four cards on every layer add up two sums in each layer. It reads up to 9,750 tokens a second, and four cards on every layer read up to 2,340. Ordinary text it writes at 186 to 251, and four cards on every layer at 218 to 266. The planner, the pack, the driver and the server for it are in the files named `pp4*` and `qwen4_pp*`; 1CatRT v2.1.0 has no such split for this model.

| Switch | What it does |
|---|---|
| `PP_SERVER` | 1CatRT's own server with tools, streaming and up to four chats. 0 is a small test server for one chat |
| `PP_CHUNKS` | The next piece of a long prompt starts while the one before is still on a later card |
| `PP_PREFIX` | A chat that goes on is not read again from its start |
| `PP_ORDERED` | In this layout a card adds up the chosen pages of a long chat in an order that changes from run to run. This sorts them first, so that the same question can give the same answer again |

## Without NVLink, all four cards on every layer

`LAYOUT=tensor`. The cards exchange over PCIe: directly if the board allows it, otherwise through the computer's memory. All figures here are for the second way. On the direct way `COPY_SCATTER`, `HC_M8` and `HC_TILES` work too, and `HOST_SUM` switches itself off. What we measured on the direct way is in the [README](../README.md#directly-over-pcie).

| Switch | What it does | Measured | Where |
|---|---|---|---|
| `COPY_SCATTER` | A half layer of a prompt ends in a sum over the four cards. The kernels fetched the parts of all others and waited for each read. Now the copy engines carry them, every card adds one quarter and the finished quarters are gathered. | Sum and gather of 4,096 rows 31.1 to 31.7 → 12.4 to 12.9 ms | `core/comm/nvlink_copy_allreduce.cu` |
| `HC_M8` | The model mixes four residual streams at every half layer. 1Cat's faster form needs a packed copy of 658 MiB, which a 16 GB card has no room for. Ours reads the model's own matrices in place. | 81 mixers at 8 rows 2,174 to 2,182 → 1,633 to 1,637 µs; with the copy 1,323 to 1,353 | `sm70/kernels/norm_quant/hc_pack.cu`, `hc_m8_weights.hpp` |
| `HC_TILES` | The same mixer loads its matrices in tiles, so that fewer reads wait for one another. | One mixer 82.4 to 83.5 → 79.2 to 80.1 µs, 483 million values equal | `sm70/kernels/norm_quant/hc_tiles.cuh` |
| `HOST_SUM` | A processor thread adds the short sums of a round, and each card fetches one result instead of three parts. | One mixer 82.4 to 83.5 → 78.2 to 79.2 µs, with `HC_TILES` 75.1 to 75.9 | `core/comm/host_sum.cpp`, `nvlink_host_sum.cu` |

## Writing

| Switch | What it does | Measured | Where |
|---|---|---|---|
| `COPY_DRAFTS` | Where the last eight tokens of an answer already stand in the chat, further back than the 2,048 tokens that the drafter sees, the next seven are copied from there as guesses. Nearer than that, and in tables and JSON, the drafter keeps the lead: it is better there. No card memory. | Passages from 60,000 to 240,000 tokens back 543 to 564 → **1,232 to 1,250** tokens a second. An answer with three quotations 573 → 832. A text repeated with small edits 1,300 to 1,369 → 1,574 to 1,625 | `onecat-engine/src/scheduler/chat_copy.rs`, `qwen4_moe/copy_drafts.rs` |
| `DCP_TILES` | Attention in chats of up to about 2,000 tokens gives each query a program of its own instead of one that takes them in turn. Only with 8-bit history. | 27 to 33 µs a layer | `sm70/kernels/attention/dcp_query_tiles.cuh` |
| `JOIN_STEP` | Three position tables and one map of the history are made in one launch instead of four. | 9 to 11 µs over five layers | `core/kernels/attention/step_slots.cuh`, `rope_kv.cu` |
| `SPLIT_TOPK` | Above temperature 0 the 20 likeliest words are found in pieces of the vocabulary. | Server: 0.04 to 0.08 ms a round | `core/kernels/spec_decode/local_topk_fp16.cu` |
| `SLIM_HC`, `SLIM_W13` | The programs of one layer are larger than the 128 KB of a card's instruction cache, so every layer loads them again. These two are smaller, with the same result. | 2.52 µs a layer; not visible in the server | `sm70/kernels/norm_quant/hc_1hop_tp4_slim.cu`, `sm70/kernels/moe/skinny_moe_nvfp4.cu` |

## Built, measured and left off

| Switch | What it was | Why it is off |
|---|---|---|
| `COUPLED_DRAFTS` | The drafter draws its guesses with the random numbers that the model will use at the same places. | No more guesses kept: 2.09, 2.04, 1.95, 4.48 tokens a round on four texts, 2.56, 2.13, 1.98, 4.43 without. From recorded scores, the best possible draw would gain 4.4 % |
| `SLIM_GDN` | A smaller program for the state layers | 1.21 µs a layer slower |
| `HC_OVERLAP` | Normalizing while the neighbours' bytes arrive | 0.0 to 1.0 µs a layer, less than the spread |
| `COPY_PATH` | 1Cat's own copy-engine path for the large sums without NVLink | 27.3 to 27.4 ms where `COPY_SCATTER` takes 12.4 to 12.9 |
| `HOST_SUM_LONG` | The processor also adds the sums of a prompt | No gain shown at 4,096 rows. It follows `HOST_SUM` when it is not set, so `config/switches` sets it to 0 |
| `SOLO_W2` | A smaller expert program for a single card | A few microseconds a layer, not more than the spread everywhere |

Tried and taken out again: writing the drafter's history while the next round starts (0.1 ms a round slower).

The model's built-in predictor (`--mtp-steps 4` with a pack made for it) in place of the drafter: 5.2 to 5.9 ms a round with four guesses, and fewer tokens a second in every text. The drafter stays.

`ROUND_CLOCK`, `READ_CLOCK`, `READ_BARE` and `RECORD_SCORES` are measuring tools: the time of every part of a round or of a prompt, and the scores behind every guess. `RECORD_SCORES` writes a file into the folder the server was started in.
