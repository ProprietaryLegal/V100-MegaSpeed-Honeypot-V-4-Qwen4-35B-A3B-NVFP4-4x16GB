# Changes

## December 31, 2026: on our own engine

- With NVLink, Qwen4 now runs on the [V100 Megaspeed Honeypot engine](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-Engine), version 5. The README leads there and has its speeds, with RadixArk's weights and with ours.
- The package on 1CatRT in this repository is unchanged. It is the one for cards without NVLink and for more chat on the cards.

## December 30, 2026: on real 16 GB cards

- [tomaptx](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-4-Qwen4-35B-A3B-NVFP4-4x16GB/issues/1) ran this build on four real 16 GB cards and sent the figures. The README has them. The build is the same.
- RUNNING.md says how to install on a machine without a network.
- The 42 GB of the computer's memory are the most that the server took, after many long chats. After the speed test it was 27. The pages say so now.

## December 29, 2026: a download that came out wrong

- `scripts/model.sh` says what to do when a file does not match its checksum: delete it and run the script again. Before, it stopped at the same file every time without a word about the way out. `tools/test_model.py` tests it.

## December 29, 2026: several chats on code

- The README has the speed of one, two and four chats that all write code. The head picture shows the speeds on code. The build is the same.
- `tools/bench.py run --chat-kinds code` measures it.

## December 28, 2026: new name

This build is now the **V100 Megaspeed Honeypot V-4**; the number is the number of cards. It was called V100-4x16GB-Qwen4-35B-A3B-NVFP4. GitHub leads old links and old clones to the new address. The code and the settings are the same.

## December 27, 2026, first release

- 1CatRT at `dda0dd0ef4` with our changes for Qwen4-35B-A3B on four 16 GB cards, with and without NVLink. [docs/kernels.md](docs/kernels.md) lists each with its switch, its gain and its file.
- The word table shared over the cards, from 1CatRT's open pull request #2252.
- The layers split over the cards for machines without NVLink (`LAYOUT=layers`, text only).
- Scripts to check the machine, build, fetch and pack the model, start, stop, test and measure.
