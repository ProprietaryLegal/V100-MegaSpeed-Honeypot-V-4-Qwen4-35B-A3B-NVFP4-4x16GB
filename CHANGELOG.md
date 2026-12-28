# Changes

## December 28, 2026: new name

This build is now the **V100 Mega Speed Honeypot V-4**; the number is the number of cards. It was called V100-4x16GB-Qwen4-35B-A3B-NVFP4. GitHub leads old links and old clones to the new address. The code and the settings are the same.

## December 27, 2026, first release

- 1CatRT at `dda0dd0ef4` with our changes for Qwen4-35B-A3B on four 16 GB cards, with and without NVLink. [docs/kernels.md](docs/kernels.md) lists each with its switch, its gain and its file.
- The word table shared over the cards, from 1CatRT's open pull request #2252.
- The layers split over the cards for machines without NVLink (`LAYOUT=layers`, text only).
- Scripts to check the machine, build, fetch and pack the model, start, stop, test and measure.
