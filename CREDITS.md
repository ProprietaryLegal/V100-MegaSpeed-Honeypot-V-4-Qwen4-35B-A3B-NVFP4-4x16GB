# Credits

- **[1CatAI and the contributors to 1CatRT](https://github.com/1CatAI/1CatRT)** wrote the engine: the Rust server, the scheduler, the kernels for this model and nearly everything this build stands on. `engine/` is their tree at `dda0dd0ef416697d28b19a355f2cc60cf89420aa` with our changes. Their licence, notices and history of third-party parts are kept in `engine/LICENSE`, `engine/NOTICE` and `engine/LICENSES`.
- **[pcie16](https://github.com/pcie16)** wrote [#2252](https://github.com/1CatAI/1CatRT/pull/2252), the option to pack this model with one word table shared over the cards. The shared table itself is 1CatAI's. We took it from the open pull request.
- **[Qwen](https://huggingface.co/Qwen/Qwen4-35B-A3B)** made the model and **[RadixArk](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4)** its NVFP4 weights.
- **[Inco AI](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2)** made the drafter, fine-tuned from RadixArk's [Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2). The method is [DFlash 2](https://inco.ai/blog/dflash2/), after [DFlash](https://github.com/z-lab/dflash). Model, weights and drafter are under the Apache License 2.0, and the scripts fetch them unchanged.
- **[DraftBridge](https://arxiv.org/abs/2612.23924)** gave us the idea of guesses copied from the chat beside a drafter's own. No code of it is here.
- **[NVIDIA](https://developer.nvidia.com/cuda-toolkit)** makes the CUDA toolkit.

The prompts of the speed test are cut from the source files of Python's standard library on the machine that runs it.
