# V-4 in detail: Qwen4-35B-A3B on four V100s

[Back to the front page](../README.md) · [Then and now](#then-and-now) · [Run it](#run-it) · [Speed](#speed) · [On one card](#on-one-card) · [Which weights](#which-weights) · [Limits](#limits) · [Without NVLink, or with more room](#without-nvlink-or-with-more-room)

The number in the name is the number of cards. Until December 28, 2026 this build was called V100-4x16GB-Qwen4-35B-A3B-NVFP4. Old links lead here.

Since December 31, 2026 it runs on our own engine, the [V100 Megaspeed Honeypot engine](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-Engine): one program in Rust with CUDA kernels for the V100, and no Python while it serves. This is [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) with [Inco AI's DFlash 2 drafter](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2). It reads text and pictures, calls tools, and answers over the OpenAI and Anthropic protocols. One chat can have 262,144 tokens.

## Then and now

Then is this page as it stood on December 28, 2026, at the hour of our last Reddit post (figures of December 27). Now is our own engine, December 31, 2026. Both with RadixArk's weights and NVLink, on the same four V100-SXM2 32 GB held to 16,144 MiB each, at 185 W and a memory clock of 1,053 MHz, asked by the same program. Tokens a second, each the mean of two runs; where the lengths of the text differ, both stand there.

| | Then | Now |
|---|---:|---:|
| Reads a prompt of about 7,000, now 8,000 tokens | 16,570 | 19,598 |
| of about 30,000, now 32,000 | 16,608 | 20,226 |
| of about 115,000, now 120,000 | 16,660 | 19,389 |
| First word of the longest of these | 6.9 s | 6.2 s |
| Writes code in a short chat | 541 | 663 |
| Legal text | 472 | 589 |
| Prose | 428 | 539 |
| Reasoning | 1,014 | 1,293 |
| Writes code in a chat of 55,000, now 61,000 | 479 | 622 |
| Repeats a passage from 225,000 (one run), now 240,000 tokens back | 1,178 | 1,427 |
| Four chats of 8,000, each on another kind of text, together | 1,099 | 1,409 |
| First word of a next turn with about 1,000 new tokens | 0.15 s | 0.09 s |
| Room for chats on 16 GB cards, tokens | 1,238,320 | 296,816 |

The room for chats is the one figure that got worse. Who needs more on 16 GB cards finds it [below](#without-nvlink-or-with-more-room).

## Run it

`run.sh` fetches the engine in the version that the file [ENGINE](../ENGINE) names and starts its [`scripts/qwen4.sh`](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-Engine/blob/main/scripts/qwen4.sh). That script checks the links between the cards, fetches the weights (49 GB), checks every file, builds the engine, packs the weights and starts the server on 127.0.0.1:8000. To do the work before the cards are free, run `./run.sh --prepare`, or `./run.sh --prepare 1` for one card.

- **Settings** go in front of the line: `WEIGHTS=pli` for our own weights, `PICTURES=1` to read pictures on four cards, `PORT`, `HONEYPOT_HOME` for the weights and packs, `CUDA` for the toolkit, `OPTIONS` for anything else the server takes. [First question, and the rest](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-Engine/blob/main/docs/qwen4-run.md).
- **It needs** Linux on x86-64, four V100 cards with 16 or 32 GB and an NVLink between each pair or one with 32 GB, NVIDIA driver 570 to 580, the [CUDA 12.8 toolkit](https://developer.nvidia.com/cuda-12-8-0-download-archive), g++ 13, Rust with `rustup`, 28 GB of free memory and 115 GB of disk, 100 for one card. [Everything it needs](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-Engine#run-it).
- **To update:** stop the server, `git pull`, and the same line again.
- **If you started this build on our engine before version 5.0.1, please update.** Until then the server could stop when a chat went on after a pause of 30 seconds. In a clone of the engine itself: stop the server, `git pull`, start it as before. [What happened](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-Engine/releases/tag/v5.0.1).

## Speed

| | RadixArk's NVFP4 | PLI Labs' NVFP4 |
|---|---:|---:|
| Reads a prompt of 8,000 tokens | 19,598 | 19,636 |
| 32,000 | 20,226 | 20,217 |
| 120,000 | 19,389 | 19,396 |
| Writes code | 663 | 657 |
| Legal text | 589 | 557 |
| Prose | 539 | 539 |
| Reasoning | 1,293 | 1,301 |
| Writes code in a chat of 61,000 | 622 | 574 |
| Repeats a passage from 240,000 tokens back | 1,427 | 1,445 |
| Four chats of different texts, together | 1,409 | 1,429 |
| Four chats of code, together | 1,227 | 1,146 |
| First word of a prompt of 120,000 | 6.2 s | 6.2 s |
| First word of the next turn, about 1,000 tokens after 61,000 | 0.09 s | 0.09 s |
| Room for chats, tokens | 296,816 | 296,816 |

Tokens a second, over HTTP, December 31, 2026; each figure is the mean of two runs, code in a short chat of four. Four V100-SXM2 32 GB, each held to 16,144 MiB, which is what the driver gives on a 16 GB card; 185 W a card, memory at 1,053 MHz. Writing: one chat of about 1,000 tokens, if no other length is given, at temperature 0. Four chats: about 8,000 tokens in each. [How to repeat them](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-Engine/blob/main/docs/qwen4-run.md#repeat-the-text-measurements).

## On one card

Since version 5.2 of the engine one V100 with 32 GB is enough: `./run.sh 0`.

| RadixArk's NVFP4 on one card | |
|---|---:|
| Reads a prompt of 8,000 tokens | 6,851 |
| 32,000 | 6,803 |
| 120,000 | 6,536 |
| Writes code | 288 |
| Legal text | 246 |
| Prose | 230 |
| Reasoning | 527 |
| Four chats of different texts, together | 579 |
| Four chats of code, together | 480 |
| First word of the next turn, about 1,000 tokens after 61,000 | 0.19 s |
| Room for chats, tokens | 268,640 |

One V100-SXM2 with all its 32 GB, 200 W, memory at 1,053 MHz, over HTTP, January 1, 2027; each figure is the mean of two runs, with texts as above. One chat can have 262,144 tokens. The attention, the shared experts and the small mixing layers, which the NVFP4 weights leave in 16 bits, are kept in 12: HumanEval with thinking off 93.3 %, HumanEval+ 89.6 %, and 93.9 and 89.6 % with all 16. It reads no pictures on one card.

## Which weights

| Weights | Start it with |
|---|---|
| [RadixArk's NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4), the default | `./run.sh 0 1 2 3` |
| [PLI Labs' NVFP4](https://huggingface.co/ProprietaryLegal/Qwen4-35B-A3B-Megaspeed-Honeypot-NVFP4), word by word 14 % closer to Qwen's 16-bit original than RadixArk's | `WEIGHTS=pli ./run.sh 0 1 2 3` |

On 4,750 public test questions ours got 89.1 % right, RadixArk's 88.9 % and Qwen's original 88.7 %. Those differences may be chance. These tests ran in vLLM on another machine, not on this engine ([how](https://huggingface.co/ProprietaryLegal/Qwen4-35B-A3B-Megaspeed-Honeypot-NVFP4#does-it-still-think-as-well)). Both use [Inco AI's DFlash 2 drafter](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2).

## Limits

- We measured on one machine: on four cards with 32 GB cards held to 16 GB, on one card with all 32. This engine has not run on 16 GB cards themselves. The package below has.
- On four 16 GB cards all chats share a room of 296,816 tokens, so long chats may have to wait for one another. On four 32 GB cards the room is 1,048,576. Four chats run at once.
- No login unless you set one, and no TLS. It listens on this machine only, unless you pass `--host`.

## Without NVLink, or with more room

On four cards our engine needs NVLink between all of them. Our package of December 27, 2026, from before it, runs without. It left the main branch on January 1, 2027. Its last state, with its source, scripts and measurements, is [here](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-4-Qwen4-35B-A3B-NVFP4-4x16GB/tree/e1aad468457c874093b96be59999d79ac790dcc8), under [its own licence](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-4-Qwen4-35B-A3B-NVFP4-4x16GB/blob/e1aad468457c874093b96be59999d79ac790dcc8/LICENSE). What only that package does:

- **Without NVLink** it reads up to 9,750 tokens a second and writes prose, law and code at 186 to 251, with the layers split over the cards: text only, room for 673,520 tokens. With all four cards on every layer (`LAYOUT=tensor`) it reads up to 2,340, writes 218 to 266, takes pictures and holds 1,321,808. [How to choose](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-4-Qwen4-35B-A3B-NVFP4-4x16GB/blob/e1aad468457c874093b96be59999d79ac790dcc8/RUNNING.md#without-nvlink).
- **With two NVLink pairs,** where the cards reach each other [directly over PCIe](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-4-Qwen4-35B-A3B-NVFP4-4x16GB/tree/e1aad468457c874093b96be59999d79ac790dcc8#directly-over-pcie), `LAYOUT=tensor` reads at about 6,300 to 6,400 and writes prose, law and code at 304 to 363.
- **With NVLink it holds more chat** on four 16 GB cards: 1,238,320 tokens.
- **It has run on real 16 GB cards.** [tomaptx](https://github.com/tomaptx) ran it on four of them on December 30, 2026 and [sent the figures](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-4-Qwen4-35B-A3B-NVFP4-4x16GB/issues/1): 14,178 MiB used on each card, and nothing ran out of memory in six runs. [Beside ours](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-4-Qwen4-35B-A3B-NVFP4-4x16GB/tree/e1aad468457c874093b96be59999d79ac790dcc8#on-real-16-gb-cards).

To take it:

```bash
git clone https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-4-Qwen4-35B-A3B-NVFP4-4x16GB qwen4-v100-package
cd qwen4-v100-package
git checkout e1aad468457c874093b96be59999d79ac790dcc8
scripts/install.sh
```

[All its measurements](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-4-Qwen4-35B-A3B-NVFP4-4x16GB/tree/e1aad468457c874093b96be59999d79ac790dcc8#measurements) · [what we changed and what it gained](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-4-Qwen4-35B-A3B-NVFP4-4x16GB/blob/e1aad468457c874093b96be59999d79ac790dcc8/docs/kernels.md) · [how it runs](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-4-Qwen4-35B-A3B-NVFP4-4x16GB/blob/e1aad468457c874093b96be59999d79ac790dcc8/RUNNING.md) · [whose work is in it](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-4-Qwen4-35B-A3B-NVFP4-4x16GB/blob/e1aad468457c874093b96be59999d79ac790dcc8/CREDITS.md)
