# V100 Megaspeed Honeypot V-4: Qwen4-35B-A3B on four 16 GB Tesla V100s

![V100 Megaspeed Honeypot V-4, Qwen4 35B on four V100s with 16 GB used of each: it reads a 120K prompt at 19,389 tokens a second, writes 663 on code in one chat and 1,227 in four, and begins to answer a next turn after 0.09 seconds](docs/img/banner.png)

**Qwen's 35B mixture of experts on four Tesla V100s from 2018** · Nick Mermiges, Esq., [PLI Labs](https://proprietarylegal.com/labs.html)

The number is the number of cards. Until December 28, 2026 this build was called V100-4x16GB-Qwen4-35B-A3B-NVFP4. Old links lead here.

**If you started this build on our engine before version 5.0.1, please update:** stop the server, `git pull`, start it as before. Until then the server could stop when a chat went on after a pause of 30 seconds. [What happened](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-Engine/releases/tag/v5.0.1).

**With NVLink between all four cards it now runs on our own engine**, the [V100 Megaspeed Honeypot engine](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-Engine): one program in Rust with CUDA kernels for the V100, and no Python while it serves. It reads text and pictures, calls tools, and answers over the OpenAI and Anthropic protocols. One chat can have 262,144 tokens.

**Without NVLink, or for more than 300,000 tokens of chats on 16 GB cards, take [the package on 1CatRT](#the-package-on-1catrt) below.** With NVLink that package has room for 1,238,320.

## Run it

```bash
git clone https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-Engine.git honeypot
cd honeypot
scripts/qwen4.sh 0 1 2 3           # the four cards, as nvidia-smi numbers them
```

The script checks the links, fetches the weights (49 GB), checks every file, builds the engine, packs the weights and starts the server on 127.0.0.1:8000. Put `PICTURES=1` in front to read pictures.

You need Linux on x86-64, four V100 cards with 16 or 32 GB and an NVLink between each pair, NVIDIA driver 570 to 580, the [CUDA 12.8 toolkit](https://developer.nvidia.com/cuda-12-8-0-download-archive), g++ 13, Rust with `rustup`, 28 GB of free memory and 115 GB of disk. [Everything it needs](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-Engine#run-it) · [First question, settings, how to repeat the measurements](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-Engine/blob/main/docs/qwen4-run.md) · [Asking it over HTTP](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-Engine/blob/main/docs/http.md)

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
| First word of the next turn, about 900 tokens after 61,000 | 0.09 s | 0.09 s |
| Room for chats, tokens | 300,464 | 300,464 |

Tokens a second, over HTTP, December 31, 2026; each figure is the mean of two runs, code in a short chat of four. Four V100-SXM2 32 GB, each held to 16,144 MiB, which is what the driver gives on a 16 GB card; 185 W a card, memory at 1,053 MHz. Writing: one chat of about 1,000 tokens, if no other length is given, at temperature 0. Four chats: about 8,000 tokens in each.

## Which weights

| Weights | Start it with |
|---|---|
| [RadixArk's NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4), the default | `scripts/qwen4.sh 0 1 2 3` |
| [PLI Labs' NVFP4](https://huggingface.co/ProprietaryLegal/Qwen4-35B-A3B-Megaspeed-Honeypot-NVFP4), word by word 14 % closer to Qwen's 16-bit original than RadixArk's | `WEIGHTS=pli scripts/qwen4.sh 0 1 2 3` |

On 4,750 public test questions ours got 89.1 % right, RadixArk's 88.9 % and Qwen's original 88.7 %. Those differences may be chance. These tests ran in vLLM on another machine, not on this engine ([how](https://huggingface.co/ProprietaryLegal/Qwen4-35B-A3B-Megaspeed-Honeypot-NVFP4#does-it-still-think-as-well)). Both use [Inco AI's DFlash 2 drafter](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2).

## Limits

- We measured on one machine, with 32 GB cards held to 16 GB. This engine has not run on 16 GB cards themselves. The 1CatRT package has.
- On 16 GB cards all chats share a room of 300,464 tokens, so long chats may have to wait for one another. On 32 GB cards the room is 1,048,576. Four chats run at once.
- No login unless you set one, and no TLS. It listens on this machine only, unless you pass `--host`.

## The package on 1CatRT

This is the build as we released it on December 27, 2026, on 1CatAI's engine, with its own scripts, settings and measurements. Everything in this repository belongs to it, and below "our engine" means 1CatRT with our changes.

**Without NVLink it reads up to 9,750 tokens a second and writes prose, law and code at 186 to 251; 1CatRT v2.1.0 reads up to 1,240 and writes 172 to 199.** With NVLink it is as fast as 1CatRT v2.1.0 on ordinary text, not faster: it reads up to 16,700 and writes 428 to 541. What is better there: an answer that repeats something from far back in the chat comes 2.1 times as fast, and 20 % more chat fits on the cards.

**Measured on four 32 GB V100s, each held to 16,144 MiB, which is what the driver gives on a real 16 GB card. On [four real 16 GB cards](#on-real-16-gb-cards) it works too: a user ran it there and sent the figures.**

This is [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) in [RadixArk's NVFP4 weights](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) with [Inco AI's DFlash 2 drafter](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2), served by [1CatRT](https://github.com/1CatAI/1CatRT) with our changes on top. It calls tools, serves several chats at once, and takes up to 262,144 tokens in one of them. With NVLink it takes text and pictures and keeps 1,238,320 tokens of chat on the cards. Without NVLink it takes text only and keeps 673,520, unless you choose the second way below.

| The same four cards | This build | 1CatRT v2.1.0 |
|---|---:|---:|
| Without NVLink, layers split, reading 149,200 new tokens | **9,750** | 1,230 |
| Without NVLink, layers split, writing prose, law and code in a chat of about 1,000 tokens | **219** | 186 |
| Without NVLink, layers split, repeating a passage from 55,000 tokens back | 222 | 222 |
| Without NVLink, layers split, room for chats, tokens | 673,520 | 1,082,576 |
| Without NVLink, `LAYOUT=tensor`, reading 149,200 new tokens | **2,340** | 1,230 |
| Without NVLink, `LAYOUT=tensor`, writing prose, law and code in a chat of about 1,000 tokens | **245** | 186 |
| Without NVLink, `LAYOUT=tensor`, repeating a passage from 55,000 tokens back | **618** | 222 |
| Without NVLink, `LAYOUT=tensor`, room for chats, tokens | **1,321,808** | 1,082,576 |
| With NVLink, reading 115,400 new tokens | **16,700** | 16,400 |
| With NVLink, writing prose, law and code in a chat of about 1,000 tokens | **480** | 479 |
| With NVLink, repeating a passage from 225,000 tokens back (one run) | **1,180** | 580 |
| With NVLink, room for chats, tokens | **1,238,320** | 1,028,016 |

Without NVLink there are two ways, and [you can choose](RUNNING.md#without-nvlink):

- **Layers split over the cards.** The scripts take this one. It reads 2.5 to 4.2 times as fast as the other and writes more with four chats at once. It cannot take pictures, and it does not copy guesses from the chat: a passage from 55,000 tokens back comes at 222 tokens a second, as in 1CatRT v2.1.0; `LAYOUT=tensor` gives 618. With one or two chats of 8,000 tokens it writes no faster than v2.1.0: 142 and 233 tokens a second against 146 and 241. It keeps less chat on the cards than v2.1.0.
- **`LAYOUT=tensor`: all four cards on every layer.** It reads up to 2,340 tokens a second and writes prose, law and code at 218 to 266. In one short chat it writes prose, law and code 6 to 27 % faster than the split, with one or two chats of 8,000 tokens about 40 %. It copies guesses and takes pictures. Where the cards reach each other [directly over PCIe](#directly-over-pcie), this way is much faster than the table says: it reads at about 6,300 to 6,400 tokens a second and writes prose, law and code at 304 to 363. So with two NVLink pairs try it first (`LAYOUT=tensor scripts/install.sh`); `scripts/status.sh` then shows `peer (no NVLink fast paths)`. If it shows `host RAM`, go back to the split unless you want pictures or faster writing in one chat.

[Run it](RUNNING.md) · [What we changed and what it gained](docs/kernels.md) · [What is left to do](ROADMAP.md) · [Credits](CREDITS.md)

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="docs/img/reading-narrow-dark.svg">
  <source media="(max-width: 600px)" srcset="docs/img/reading-narrow-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/reading-dark.svg">
  <img alt="Tokens a second reading a new prompt, with and without NVLink, this build and 1CatRT v2.1.0 on the same cards" src="docs/img/reading-light.svg">
</picture>

### Run the package

You need Linux on x86-64, four Tesla V100 with 16 or 32 GB, 44 GB of free memory (31 without NVLink), 100 GB of disk, NVIDIA driver 525 to 580, the CUDA 12.8 toolkit, CMake, Ninja, g++ and Rust. NVLink is not needed: the scripts look at the links and choose how the model is laid out.

```bash
git clone https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-4-Qwen4-35B-A3B-NVFP4-4x16GB.git qwen4-v100
cd qwen4-v100
scripts/install.sh
```

It checks the cards, builds the engine, fetches the model (47 GB; [without a network](RUNNING.md#a-machine-without-a-network)) and packs it for four cards, starts the server and asks it questions with known answers. Then:

```bash
curl http://127.0.0.1:18049/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Why is the sky blue? One sentence."}]}'
```

The server takes up to about 42 GB of the computer's memory after many long chats (27 after the speed test), without NVLink about 28. Of that, 20.5 are for the model's word table. [RUNNING.md](RUNNING.md) has the single steps, the settings and what to do when something fails.

### What we changed

- **Without NVLink, the layers are split over the cards.** Each card holds 8 to 11 of the 40 layers and hands its rows to the next, so a step crosses the slow link a few times instead of in every layer. The pieces of a long prompt follow each other through the four cards.
- **The other way without NVLink puts all four cards on every layer** (`LAYOUT=tensor`). There they exchange a prompt's sums in quarters with their copy engines, and the processor adds the short sums of a writing step.
- **Where an answer quotes the chat, the next words are copied from there as guesses**, when all four cards work on every layer. The model checks them like any other guess.
- **Tables that every card kept whole are shared or computed when needed.** That is where the room for chats comes from.

Ordinary text with NVLink gets nothing from this: 1CatRT mostly takes three guesses a round there, and our shorter kernels serve seven. [docs/kernels.md](docs/kernels.md) has every change with its gain, and the ones that did not work.

### Measurements

December 27, 2026, four V100-SXM2-32GB at a power limit of 185 W, memory raised to 1,053 MHz (the cards ship at 877), the other model servers on the machine stopped. Other processor work ran at times. Every figure, and every length of a text, is the mean of two runs, or one where a table says so; all of them are in [docs/results](docs/results), and 1CatRT v2.1.0 got the same questions on the same cards. Our engine starts 34 commits after v2.1.0; what 1Cat gained in those 34 commits is in our figures too. "Without NVLink" means the same board with its NVLink switched off in the engine (`ONECAT_DISABLE_NVLINK=1`); everything then goes through the computer's memory, and all four cards share one PCIe link on this board. 1CatRT v2.1.0 can only put all cards on every layer for this model, so the same figures of it stand beside both of our ways. The prompts are source files of Python's standard library; none was read twice. `scripts/bench.sh` repeats it with texts of these lengths.

#### Reading a new prompt

|  | Prompt, tokens | Tokens a second | First word after | 1CatRT v2.1.0 | Gain |
|---|---:|---:|---:|---:|---:|
| Without NVLink, layers split | 10,725 | **5,953** | 1.76 s | 1,240 | +380 % |
|  | 43,960 | **8,786** | 4.95 s | 1,237 | +610 % |
|  | 149,194 | **9,746** | 15.3 s | 1,229 | +693 % |
| Without NVLink, `LAYOUT=tensor` | 10,725 | **2,343** | 4.58 s | 1,240 | +89 % |
|  | 43,960 | **2,342** | 18.8 s | 1,237 | +89 % |
|  | 149,194 | **2,341** | 63.7 s | 1,229 | +90 % |
| With NVLink | 7,070 | **16,570** | 0.43 s | 16,920 | -2 % |
|  | 30,460 | **16,608** | 1.83 s | 16,916 | -2 % |
|  | 115,395 | **16,660** | 6.93 s | 16,404 | +2 % |

#### Writing in one chat

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="docs/img/writing-narrow-dark.svg">
  <source media="(max-width: 600px)" srcset="docs/img/writing-narrow-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/writing-dark.svg">
  <img alt="Tokens a second writing prose, law, code and reasoning in one chat, with and without NVLink, this build and 1CatRT v2.1.0 on the same cards" src="docs/img/writing-light.svg">
</picture>

Answers of 400 tokens at temperature 0. The speed depends on how many guesses the text lets the model keep. A round is up to seven guesses and their check; with all four cards on every layer the server changes their number with the load. It takes 11.8 ms with the layers split, 10.3 with `LAYOUT=tensor` and 5.2 with NVLink; 1CatRT v2.1.0 takes 13.8 without NVLink and 5.3 with NVLink.

<details><summary>The figures, also at temperature 1</summary>

|  | Text | Prompt, tokens | Temperature 0 | 1CatRT | Temperature 1 | 1CatRT |
|---|---|---:|---:|---:|---:|---:|
| Without NVLink, layers split | Prose | 1,024 | **186** | 172 | **170** | 148 |
|  | Law | 992 | **219** | 187 | **193** | 159 |
|  | Code | 984 | **251** | 199 | **179** | 161 |
|  | Reasoning | 1,002 | **484** | 324 | **393** | 310 |
| Without NVLink, `LAYOUT=tensor` | Prose | 1,024 | **218** | 172 | **215** | 148 |
|  | Law | 992 | **251** | 187 | **231** | 159 |
|  | Code | 984 | **266** | 199 | **221** | 161 |
|  | Reasoning | 1,002 | **468** | 324 | **417** | 310 |
| With NVLink | Prose | 1,030 | **428** | 429 | **378** | 380 |
|  | Law | 973 | **472** | 470 | **392** | 408 |
|  | Code | 1,022 | **541** | 538 | **464** | 456 |
|  | Reasoning | 1,028 | **1,014** | 917 | **1,004** | 876 |
|  | Prose | 55,964 | **408** | 389 | **358** | 355 |
|  | Law | 60,570 | **435** | 456 | **391** | 414 |
|  | Code | 55,465 | **479** | 475 | **415** | 404 |
|  | Reasoning | 75,786 | **1,002** | 846 | **833** | 810 |

</details>

#### Repeating a passage of the chat

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="docs/img/quoting-narrow-dark.svg">
  <source media="(max-width: 600px)" srcset="docs/img/quoting-narrow-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/quoting-dark.svg">
  <img alt="Tokens a second repeating a passage of the chat, by how far back it lies, before and after" src="docs/img/quoting-light.svg">
</picture>

<details><summary>The figures</summary>

|  | Tokens back | Tokens a second | 1CatRT v2.1.0 | Kept a round | 1CatRT |
|---|---:|---:|---:|---:|---:|
| Without NVLink, layers split | 1,200 | **647** | 481 | 7.9 | 7.9 |
|  | 55,000 | **222** | 222 | 3.7 | 3.3 |
| Without NVLink, `LAYOUT=tensor` | 1,200 | **738** | 481 | 7.9 | 7.9 |
|  | 55,000 | **618** | 222 | 7.3 | 3.3 |
| With NVLink | 1,500 | **1,581** | 1,355 | 7.9 | 7.9 |
|  | 80,000 | **1,288** | 594 | 7.3 | 3.3 |
|  | 153,000 | **1,300** | 627 | 7.4 | 3.6 |
|  | 225,000 (one run) | **1,178** | 580 | 7.3 | 3.4 |

</details>

#### Several chats, and the next turn

Chats of 8,000 tokens each, one of every kind of text in turn.

|  | Chats at once | Tokens a second together | Slowest chat | 1CatRT together | Gain |
|---|---:|---:|---:|---:|---:|
| Without NVLink, layers split | 1 | **142** | 142 | 146 | -3 % |
|  | 2 | **233** | 109 | 241 | -3 % |
|  | 4 | **600** | 106 | 379 | +58 % |
| Without NVLink, `LAYOUT=tensor` | 1 | **202** | 202 | 146 | +38 % |
|  | 2 | **323** | 156 | 241 | +34 % |
|  | 4 | **421** | 86 | 379 | +11 % |
| With NVLink | 1 | **425** | 425 | 377 | +13 % |
|  | 2 | **666** | 312 | 682 | -2 % |
|  | 4 | **1,099** | 232 | 1,108 | -1 % |

When all of them write code, at temperature 0 (December 29, 2026; mean of four runs):

| Tokens a second together | 1 chat | 2 chats | 4 chats |
|---|---:|---:|---:|
| Without NVLink, layers split | 190 | 297 | **481** |
| With NVLink | 493 | 812 | **1,074** |

In a mix the reasoning chat writes about twice as fast as code, so a mix can come to more than four chats of code.

|  | New tokens | In a chat of | First word after | 1CatRT v2.1.0 |
|---|---:|---:|---:|---:|
| Without NVLink, layers split | 869 | 54,958 | **0.34 s** | 0.78 s |
| Without NVLink, `LAYOUT=tensor` | 869 | 54,958 | **0.45 s** | 0.78 s |
| With NVLink | 892 | 55,492 | **0.15 s** | 0.10 s |

#### Directly over PCIe

Where the cards can reach each other's memory over PCIe, `LAYOUT=tensor` does not go through the computer's memory. We measured that on two pairs of cards on two boards, NVLink inside each pair, each card held to 16,144 MiB; every figure is the mean of two runs. The cards were mixed: power limit 185 W on one part and 200 W on the other, memory clock 1,053 and 877 MHz. 1CatRT v2.1.0 did not run on them.

It read 7,028 tokens at 6,407 tokens a second and 29,366 tokens at 6,332. The first word of a turn with 1,331 new tokens in a chat of 59,101 came after 0.25 s. A passage from 1,100 tokens back was repeated at 1,138 tokens a second, and one chat of 8,000 tokens wrote 257.

| Writing in one chat | Prompt, tokens | Temperature 0 | Temperature 1 |
|---|---:|---:|---:|
| Prose | 1,078 | **304** | **277** |
| Law | 1,091 | **317** | **334** |
| Code | 1,033 | **363** | **287** |
| Reasoning | 1,052 | **732** | **706** |

Reading was measured up to 29,400 tokens only. Several chats at once and the test with long growing chats did not run there. The split read long prompts faster than that: 8,786 tokens a second at 43,960 tokens, on the board of the other measurements.

#### Memory and long chats

With NVLink, 3 minutes of growing chats side by side: 219 requests with prompts of up to 240,079 tokens, none failed, all 41 names from the start of a chat were still known, and no card ever held more than 14,191 of the 16,144 MiB. Without NVLink, layers split, 6 minutes: 168 requests, none failed, all 32 names known. Without NVLink, `LAYOUT=tensor`, 3 minutes: 32 requests, none failed, all 7 names known.

#### On real 16 GB cards

[tomaptx](https://github.com/tomaptx) ran this build on four V100-SXM2-16GB with NVLink on December 30, 2026, and [sent the figures](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-4-Qwen4-35B-A3B-NVFP4-4x16GB/issues/1). It took 14,178 MiB on each card, our checks and card tests passed, and nothing ran out of memory in six runs of `scripts/bench.sh`. The build was installed by hand, with the steps of our scripts, because that machine has no network.

| Tokens a second | Ours, 185 W, memory 1,053 MHz | tomaptx, 185 W, memory 877 MHz | 220 W, 877 MHz | 250 W, 877 MHz | 300 W, 877 MHz |
|---|---:|---:|---:|---:|---:|
| Reading 115,000 new tokens | 16,660 | 16,080 | 17,030 | 17,830 | 18,480 |
| Writing prose in a chat of about 1,000 tokens | 428 | 389 | 405 | 408 | 401 |
| Writing law | 472 | 462 | 464 | 447 | 462 |
| Writing code | 541 | 514 | 492 | 528 | 490 |
| Four chats of different texts at once | 1,099 | 1,086 | 1,034 | 1,045 | 1,073 |

Ours are the 32 GB cards held to 16,144 MiB, from the tables above. tomaptx's columns for 185 and 300 W are the means of two runs, the others one run. More power helps the reading, not the writing.

### Limits

- We ran it on one machine with 32 GB cards, December 27 and 29, 2026, and not on cards without NVLink.
- With the layers split, which is what the scripts choose without NVLink: text only, and at most four chats at once. [The setting for pictures and the other limits](RUNNING.md#without-nvlink).
- On a machine where every card has a PCIe link of its own, both ways without NVLink should be faster than here. We could not measure that. Directly over PCIe we measured only one arrangement: two pairs of cards on two boards, NVLink inside each pair.
- At the stock memory clock of 877 MHz the cards are somewhat slower. tomaptx's read 1 to 4 % slower than ours at the same 185 W, and wrote prose, law and code 3 to 7 % slower on average over six runs.
- Attention history is 8-bit, experts are RadixArk's NVFP4. We round nothing further than 1CatRT does.
- We did not test the model's answers for quality.
- There is no login and no TLS. It listens on this machine only, unless you pass `--host`.

## License

Our engine is under the [Apache License 2.0](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-Engine/blob/main/LICENSE). What follows is about this repository, the package on 1CatRT.

1CatRT is under the [MIT + NO CLAUDE License](LICENSE) (MITNC-1.0), and so is this whole repository. Read Section 2 before you pass it on. The model and the drafter are under the Apache License 2.0 and are not part of this repository. See [NOTICE](NOTICE) and [CREDITS](CREDITS.md).
