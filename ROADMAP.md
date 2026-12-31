# What is left to do

This list is about the package on 1CatRT.

## Cards

- **Cards without NVLink.** We have none. If you run it on them, please open an issue with what `scripts/check.sh --hardware`, `scripts/status.sh` and `scripts/bench.sh` print, as [tomaptx did](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-4-Qwen4-35B-A3B-NVFP4-4x16GB/issues/1) for real 16 GB cards.

## With NVLink

- **Our shorter kernels for three guesses. This is the next step.** `DCP_TILES`, `JOIN_STEP` and `HC_TILES` serve rounds of seven guesses. 1CatRT's scheduler took three in 4,706 of 7,476 rounds, and there they do nothing, so ordinary text is no faster than in 1CatRT. They need a form for four rows.
- **Seven guesses while only one chat writes**, and the scheduler's own number with more. Always seven made one chat 3.4 % faster and two chats much slower.

## Without NVLink

- **With the layers split, a new chat that begins like an old one takes its place**, for example with the same long list of tools. The old chat is then read again.
- **With the layers split, the same prompt sent twice at once** is answered one after the other: the second waits for the whole first answer.
- **With the layers split, a long prompt slows the other chats** while it is read.
- **Pictures with the layers split.** Its pack has no weights for them and its server refuses them.
- **Copied guesses with the layers split.** `COPY_DRAFTS` is not connected to its driver.
- **NVLink inside pairs.** Two pairs of cards could use their links between the first and second, and the third and fourth card.
- **Direct exchange over PCIe.** With `LAYOUT=tensor` the engine takes it where the board allows it, and all our kernels but `HOST_SUM` work there. What we measured on the direct way is in the [README](README.md#directly-over-pcie). The start script does not yet choose this way by itself: with two NVLink pairs it takes the split, which always goes through the computer's memory.

## Writing

- **Fifteen copied words a round** instead of seven: 18 to 20 % faster on far quotations in a first test, one greedy chat only, unfinished.
- **The drafter looks at far pages of the chat.** It sees 2,048 tokens. [HiDraft](https://arxiv.org/abs/2612.14420) shows it the pages that the model itself reads.

## Reading and memory

- **A page index that one head scores first** ([Linear Indexer](https://arxiv.org/abs/2612.38694)). The share of the index in the reading time has to be measured before.
- **The page index split over the cards** (`--qsa-index sharded-fp16`): about 15 % more room for chats. Its reading speed is not measured.

## Server

- **1CatRT's newest main.** We are 34 commits after v2.1.0.
- **The answers' quality** with 8-bit history and NVFP4 experts against the full model. Not measured.
