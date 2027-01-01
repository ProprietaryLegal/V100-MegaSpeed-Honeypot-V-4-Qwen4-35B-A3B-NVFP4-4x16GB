# Changes

## January 1, 2027: version 5.2 of the engine

- **One V100 with 32 GB is enough:** `./run.sh 0`. [Figures](docs/details.md#on-one-card).
- On four cards a long text that several people ask about is read once, and people who are writing go on while somebody else's long text is read. Two and four chats that go on together write 851 and 1,396 tokens a second, 746 and 1,206 in version 5.1; that is the level of the table again. [All of it](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-Engine/releases/tag/v5.2).
- The room for chats on four 16 GB cards is 296,816 tokens; it was 300,464.

## January 1, 2027: our own build

- This repository holds only what runs on [our own engine](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-Engine): `run.sh`, which fetches, builds and starts it, and [the details](docs/details.md). It is under the Apache License 2.0.
- `run.sh` fetches version [5.1.1](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-Engine/releases/tag/v5.1.1) of the engine. The program is the one of 5.1, and so are the figures.
- The package of December 27, 2026, which also runs without NVLink, left the main branch. [Its last state](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-4-Qwen4-35B-A3B-NVFP4-4x16GB/tree/e1aad468457c874093b96be59999d79ac790dcc8) stays, and [its changes](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-4-Qwen4-35B-A3B-NVFP4-4x16GB/blob/e1aad468457c874093b96be59999d79ac790dcc8/CHANGELOG.md) too.

## December 31, 2026: on our own engine

- With NVLink, Qwen4 now runs on the V100 Megaspeed Honeypot engine, version 5, with RadixArk's weights or with ours.

## December 28, 2026: new name

This build is now the **V100 Megaspeed Honeypot V-4**; the number is the number of cards. It was called V100-4x16GB-Qwen4-35B-A3B-NVFP4. GitHub leads old links and old clones to the new address.
