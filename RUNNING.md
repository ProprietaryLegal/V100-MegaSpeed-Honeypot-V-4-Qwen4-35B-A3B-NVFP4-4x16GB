# Run Qwen4-35B-A3B on four V100s

This is about the package on 1CatRT in this repository. With NVLink, [our own engine](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-Engine/blob/main/docs/qwen4-run.md) is what we recommend.

## What you need

- **Four Tesla V100 with 16 or 32 GB.** SXM2 or PCIe. With NVLink between all four, every card works on every layer. Without it the scripts [split the layers](#without-nvlink) over the cards. `nvidia-smi topo -m` shows `NV1` or `NV2` where there is a link.
- Linux on x86-64 (we use Ubuntu 24.04) and NVIDIA driver 525 to 580 (we use 580, the last branch for these cards).
- 44 GB of free memory, 31 with the layers split. `LAYOUT=tensor` without NVLink also needs two processors that nothing else keeps busy.
- 100 GB of disk: 47 GB for the model and 46 GB for the weights packed for the cards. The server reads only the pack, so you may delete the model folder afterwards.
- To build: the [CUDA toolkit 12.8](https://developer.nvidia.com/cuda-12-8-0-download-archive), CMake 3.20 or newer, Ninja, g++ (we use 13) and Rust with `rustup` (it fetches version 1.95.0 by itself). Python 3.10 or newer for the checks and the speed test; the server does not need it. On Ubuntu: `sudo apt install cmake ninja-build g++ curl`.

## The steps

`scripts/install.sh` runs these. Go on with the one that failed.

| Step | What it does |
|---|---|
| `scripts/check.sh --hardware` | Looks at the cards, the links, the disk, the memory and the port. Changes nothing. |
| `scripts/build.sh` | Builds the kernels and the server. 3 minutes on 32 processors. |
| `scripts/model.sh` | Fetches the model and the drafter at fixed revisions, checks each file, and packs them for four cards (98 seconds on an NVMe drive, 8 minutes on a slow disk). Goes on where it stopped. |
| `scripts/start.sh` | Looks at the cards, starts the server and waits until it answers (15 seconds on our machine). |
| `scripts/check.sh` | Asks a sum, a tool call, the colours of a picture (not with the layers split) and a name hidden in front of a long text. |
| `scripts/status.sh`, `scripts/stop.sh` | Is it running, with how much memory, by which way between the cards; end it. |

## A machine without a network

Get everything on a machine that has one, in a clone of this repository:

```bash
(cd engine && cargo fetch --locked --manifest-path crates/Cargo.toml)   # Rust 1.95.0 and the libraries, into ~/.rustup and ~/.cargo
hf download RadixArk/Qwen4-35B-A3B-NVFP4 --revision b5e5f103d0413640b83981af5b9cb932fd0e6d53 --local-dir model
hf download incoai/Qwen4-35B-A3B-DFlash2 --revision c57d1bbcaafd9d1f76926faeec721d46328d4272 --local-dir drafter
```

Carry over the clone, `~/.rustup` and `~/.cargo`, and put `model` and `drafter` into `~/.local/share/v100-qwen4/`. With the toolkit and the programs above on that machine, `scripts/install.sh` fetches nothing: it finds the files there and checks each one.

## Settings

Set them in the shell, the same for every step.

| Name | Default | |
|---|---|---|
| `CUDA_VISIBLE_DEVICES` | `0,1,2,3` | the four cards, by PCI order |
| `LAYOUT` | by the links | `tensor`: all four cards work on every layer. `layers`: each card holds a run of the layers. See [below](#without-nvlink) |
| `QWEN4_HOME` | `~/.local/share/v100-qwen4` | model, pack, build, logs |
| `MODEL_DIR`, `DRAFTER_DIR`, `PACK_DIR`, `BUILD_DIR` | below it | to put them on other disks |
| `CUDA_HOME` | `/usr/local/cuda-12.8` | the toolkit |
| `PORT` | `18049` | where it listens |
| `HOLD_MIB` | not set | `16144` makes 32 GB cards behave like 16 GB ones, as in our measurements |
| `ONECAT_DISABLE_NVLINK` | not set | `1` switches NVLink off in the engine, as in our measurements without it. The scripts then split the layers, unless you set `LAYOUT=tensor` |

Words after `scripts/start.sh` go to the server and win over the script's own. Useful ones:

| Words | |
|---|---|
| `--max-concurrency 8` | more chats at once (the script says 4) |
| `--max-context 131072` | the longest chat (the script says 262144) |
| `--host 0.0.0.0` | listen for other machines; there is no login |
| `--no-spec-dynamic` | always seven guesses: 3.4 % faster with NVLink if you only ever run one chat, slower with several chats and through the computer's memory |
| `--default-greedy` | temperature 0 when a request names none |
| `--kv-codec fp16` | attention history in 16 bits: half the room for chats, and `DCP_TILES` is off |

With the layers split only `--max-context`, `--host` and `--default-greedy` of these work, and at most four chats.

`onecat serve --help` lists them all. The switches of our own changes are in [config/switches](config/switches), and in [config/switches-layers](config/switches-layers) for the layers split; `ONECAT_Q4_COPY_DRAFTS=0 scripts/start.sh` turns one off. With all four cards on every layer, `ONECAT_VISION=0` leaves the pictures out and makes more room for chats. `--mtp-steps 0` (no drafter) needs `ONECAT_Q4_COPY_DRAFTS=0 ONECAT_Q4_SPLIT_TOPK=0` with it.

## Without NVLink

When NVLink does not connect all four cards, the scripts split the layers: each card holds 8 to 11 of the 40, and what it computed goes to the next card through the computer's memory. `LAYOUT=tensor` puts all four cards on every layer instead: for pictures, or when one or two chats read little and write much. With two NVLink pairs try `LAYOUT=tensor` first: directly over PCIe it is much faster than the table below says ([figures](README.md#directly-over-pcie)).

| Without NVLink | `LAYOUT=layers` | `LAYOUT=tensor` |
|---|---|---|
| Chosen by itself | yes | no, only when NVLink connects all four |
| Each card | holds 8 to 11 layers | works on every layer |
| Takes | text and tools | text, tools and pictures |
| Reads new prompts | up to 9,750 tokens a second | up to 2,340 |
| Writes prose, law and code in one short chat | 186 to 251 tokens a second | 218 to 266 |
| Writes with 1, 2, 4 chats of 8,000 tokens at once, together | 142, 233, 600 tokens a second | 202, 323, 421 |
| Chats at once | up to four | four, more with `--max-concurrency` |
| Room for chats | 673,520 tokens. One chat may be 262,144 long, the others about 137,000 each | 1,321,808 tokens, shared by all |
| The computer's memory | about 28 GB | about 36 GB |
| Packed weights | 46 GB in `pack-layers` | 46 GB in `pack` |

```bash
LAYOUT=tensor scripts/model.sh   # each layout has its own pack; the model is fetched again only if you deleted it
LAYOUT=tensor scripts/start.sh
```

With the layers split:

- An answer ends at 32,768 tokens, or at half of a shorter `--max-context`, unless the program asks for more (`--default-max-tokens` sets another limit). A program that asks for very large answers gets one chat at a time, and near the full context no guesses.
- Only one chat at a time can be longer than about 137,000 tokens, its answer's limit included. A chat that finds no room waits.
- When you stop an answer, the next turn reads that whole chat again.
- A thinking limit, a forced tool or JSON form and penalties switch the guesses off, and the answer comes slower.
- Copied guesses work only with `LAYOUT=tensor`.

## Memory

**The cards.** The server uses up to 90 % of each card. On 16 GB that leaves room for 1,238,320 tokens of chat with NVLink. Without it there is room for 1,321,808 with `LAYOUT=tensor` and 673,520 with the layers split. On 32 GB cards that is more room; we measured only with the 16 GB limit.

**The computer.** Up to about 42 GB with NVLink after many long chats (27 after the speed test), without it 36 with `LAYOUT=tensor` and 28 with the layers split. 20.5 of it are the word table, which the server locks in memory. `scripts/status.sh` shows what it has now. If your shell may not lock so much, the start script says so: put `<your user> - memlock unlimited` into `/etc/security/limits.d/memlock.conf` and log in again.

## Talking to it

The server speaks the OpenAI protocol (`/v1/chat/completions`, `/v1/completions`, `/v1/responses`) and Anthropic's (`/v1/messages`). The model's name is `qwen4-35b-a3b`. Without a temperature in the request it samples as the model's own settings say. `"enable_thinking": false` in a request leaves the thinking out.

## When something fails

- **`Card 2 is in use`**: another program holds it. The scripts never stop anything that they did not start.
- **`NVLink between 2 of 6 pairs`**: this is two pairs of cards. The scripts split the layers and do not use the links inside the pairs. With `LAYOUT=tensor` the engine tries to exchange directly over PCIe and uses the computer's memory if that fails. The log says which, and `scripts/status.sh` shows it: `nvlink`, `peer (no NVLink fast paths)` or `host RAM`. Try that first, and go back to the split if it shows `host RAM`. What we measured on the direct way is in the [README](README.md#directly-over-pcie). If it hangs or answers wrongly, set `ONECAT_DISABLE_NVLINK=1`.
- **The build stops**: the first error is in the output; `scripts/build.sh` goes on where it stopped.
- **The server ends while starting**: the script shows the last lines of its log, `$QWEN4_HOME/run/server.log`.
- **Writing stutters with `LAYOUT=tensor` and without NVLink**: the processors are busy. `LAYOUT=tensor ONECAT_Q4_HOST_SUM=0 scripts/start.sh` leaves the sums to the cards.
- **An `Xid` line in `dmesg`**: note the number, end the server, and look at the card before you start again.
