# V100 Megaspeed Honeypot V-4: Qwen4-35B-A3B on four 16 GB Tesla V100s

![V100 Megaspeed Honeypot V-4, Qwen4 35B on four V100s with 16 GB used of each: it reads a 120K prompt at 19,389 tokens a second, writes 663 on code in one chat and 1,227 in four, and begins to answer a next turn after 0.09 seconds](docs/img/banner.png)

**Qwen's 35B mixture of experts on four Tesla V100s from 2018** · Nick Mermiges, Esq., [PLI Labs](https://proprietarylegal.com/labs.html)

It runs on [our own engine](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-Engine) in Rust and CUDA, with NVLink between the cards and 16 GB used of each. It reads text and pictures, calls tools, holds chats of up to 262,144 tokens, and speaks the OpenAI and Anthropic APIs.

<picture>
  <source media="(max-width: 600px)" srcset="docs/img/then-now-narrow.png">
  <img alt="Then and now, Qwen4 35B on the same four V100s with NVLink. On December 28, 2026, the day of our last Reddit post: reading a 120K prompt 16,660 tokens a second, writing code 541 in one chat, four chats together 1,099, the next turn after 0.15 seconds. Now: 19,389, 663, 1,409 and 0.09 seconds" src="docs/img/then-now.png" width="100%">
</picture>

## Run it

```bash
git clone https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-4-Qwen4-35B-A3B-NVFP4-4x16GB qwen4-v100
cd qwen4-v100
./run.sh 0 1 2 3      # four cards with NVLink, as nvidia-smi numbers them
./run.sh 0            # or one card with 32 GB
```

`run.sh` fetches and builds the engine, downloads the weights (49 GB), checks every file, packs them for the cards and serves on 127.0.0.1:8000. Put `PICTURES=1` in front to read pictures (four cards only), or `WEIGHTS=pli` for [our own NVFP4](https://huggingface.co/ProprietaryLegal/Qwen4-35B-A3B-Megaspeed-Honeypot-NVFP4), 14 % closer to Qwen's original than RadixArk's.

You need four V100s with 16 or 32 GB and an NVLink between each pair, or one V100 with 32 GB. You also need 28 GB of free memory, 115 GB of disk (100 for one card), NVIDIA driver 570 to 580, the [CUDA 12.8 toolkit](https://developer.nvidia.com/cuda-12-8-0-download-archive), g++ 13 and Rust with `rustup`. [Settings and updates](docs/details.md#run-it).

## Speed

| | |
|---|---:|
| Reads a prompt of 8,000 tokens | 19,598 |
| Reads a prompt of 120,000 tokens | 19,389 |
| Writes code, one chat | 663 |
| Writes prose, one chat | 539 |
| Four chats of different texts, together | 1,409 |
| First word of the next turn | 0.09 s |

Tokens a second, 185 W a card, December 31, 2026. [Every figure, for both weights, and how it was measured](docs/details.md#speed).

**On one V100 with 32 GB** it reads a prompt of 120,000 tokens at 6,536 tokens a second, writes code at 288 in one chat, and 579 in four chats together. The next turn begins after 0.19 s (200 W, January 1, 2027). [More](docs/details.md#on-one-card).

## Good to know

- On four cards we measured with 32 GB cards held to 16 GB, on one card with all 32. Our engine has not run on 16 GB cards themselves.
- On four 16 GB cards all chats share 296,816 tokens; our earlier package held 1,238,320. On four 32 GB cards it is 1,048,576. Four chats run at once.
- <a id="directly-over-pcie"></a><a id="on-real-16-gb-cards"></a><a id="measurements"></a>**Without NVLink** between all of them it does not start on four cards; one card needs none. For cards without it, and for more room on 16 GB cards, take [our package of December 27](docs/details.md#without-nvlink-or-with-more-room).
- Did you start it before version 5.0.1 of the engine? Please [update](docs/details.md#run-it).
- No login unless you set one, and no TLS.

## More

[Details](docs/details.md) · [Changes](CHANGELOG.md) · [First question, settings, repeating the measurements](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-Engine/blob/main/docs/qwen4-run.md) · [Asking it over HTTP](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-Engine/blob/main/docs/http.md)

## Credits and licence

[Apache License 2.0](LICENSE). The weights are not part of this repository; they are under the same licence. Made by [Qwen](https://huggingface.co/Qwen/Qwen4-35B-A3B) (the model), [RadixArk](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) (its 4 bits) and [Inco AI](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2) (the drafter). Whose work is in the engine: [its credits](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-Engine#credits). Thanks to 1CatAI, on whose server this build began, to [pcie16](https://github.com/pcie16), and to [tomaptx](https://github.com/tomaptx), who ran it on real 16 GB cards.
