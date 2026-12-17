# Mistral 5 NemoChonk on NVIDIA GB10

A Docker image that runs **Mistral 5 Nano** ([NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview))
on an NVIDIA **GB10** machine (DGX Spark, ASUS Ascent GX10 and the like: SM121, aarch64, 128 GB unified memory),
using [Mistral's vLLM fork](https://github.com/mistral/Mistral5-NemoChonk-Preview).

The fork supports Hopper (SM90) and datacenter Blackwell (SM100/SM103) only. On GB10 its default MoE path
(FlashInfer CuTe-DSL) and its compiled FlashMLA sparse-MQA kernels do not run. This image sends GB10 down the
fork's Hopper routes instead, which work there:

| Part | Kernels on GB10 |
| --- | --- |
| 28 MXFP4 routed-expert layers (+ MTP) | [Humming](https://pypi.org/project/humming-kernels/) indexed MoE, which ships SM120/SM121 kernels |
| 8 sparse MQA attention layers (+ MTP) | the fork's Triton sparse-MQA kernels |
| 32 GDP (gated DeltaProduct) layers | the fork's non-SM100 fallback |

## How it is built

No CUDA compilation. The [`Dockerfile`](Dockerfile) follows the fork's own "precompiled" install route:

1. Start from the official `vllm/vllm-openai:nightly-5443de9e…` image: the fork's upstream base commit, so its
   compiled ops match the fork's Python code. It has an arm64 build.
2. Fetch the fork at a pinned commit, install its extra requirements (`mistral_common` 2.x, `humming-kernels`,
   `flashinfer-python`, …) and copy its `vllm/` package over the installed one.
3. Run [`patch_gb10.py`](patch_gb10.py), which changes three architecture checks so SM12x is treated like SM90
   for the MoE backend and accepted by the sparse-MQA backend. It fails the build if a target line has moved.

```bash
docker build -t nemochonk-vllm .
```

The image is about 43 GB.

## Run

Get the weights from [Hugging Face](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) (about 59 GB),
then:

```bash
docker run -d --name nemochonk --gpus all --ipc host -p 8000:8000 \
  -v /path/to/NemoChonk-Nano-95B-A7B-Preview:/models/NemoChonk-Nano-95B-A7B-Preview:ro \
  nemochonk-vllm \
  /models/NemoChonk-Nano-95B-A7B-Preview \
  --served-model-name mistralai/NemoChonk-Nano-95B-A7B-Preview \
  --tokenizer-mode mistral --config-format mistral --load-format mistral \
  --speculative-config '{"method": "mtp", "num_speculative_tokens": 3}' \
  --reasoning-parser mistral --tool-call-parser mistral --enable-auto-tool-choice \
  --max-model-len 1048576 --gpu-memory-utilization 0.85
```

Startup takes about 4 minutes. With `--gpu-memory-utilization 0.85` the weights take about 60 GiB and the KV
cache about 32 GiB, which holds about 5.6M tokens. The memory is unified, so nothing else large can run on the
machine at the same time.

Use Mistral's recommended sampling (`temperature=1.0`, `top_p=1.0`, `min_p=0.005`) and set `reasoning_effort`
to `low`, `high` or `max`:

```bash
curl http://localhost:8000/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model": "mistralai/NemoChonk-Nano-95B-A7B-Preview",
  "messages": [{"role": "user", "content": "How many primes are there below 100?"}],
  "reasoning_effort": "high", "temperature": 1.0, "top_p": 1.0, "min_p": 0.005
}'
```

## Status

It works: answers are correct, and reasoning comes back separately from the answer. It is not fast.

- First measurements, one user, MTP with 3 draft tokens: about **18–27 tokens/s**, with a mean acceptance length
  of about 2.3.
- The MoE runs with BF16 activations (`HummingIndexedExperts [w=float4e2m1, a=none]`), not the checkpoint's
  MXFP8 activations. This should be at least as accurate, but it is slower.
- Mistral calls the fork a reference implementation ("not max brrrr"), and its fastest kernels are SM100-only.
- Not tested yet: long contexts, vision input, tool calling, several users at once, and output quality against an
  SM90/SM100 run of the fork.
- `No module named 'vllm._C'` printed at build time is harmless: the base image prints it too.

## Licenses

- This repository (the Dockerfile, the patch script and this README): [Apache-2.0](LICENSE).
- Mistral's vLLM fork, vLLM, Humming, FlashInfer and mistral_common: Apache-2.0. The image fetches them at build
  time; the patch modifies three lines of the fork in the image.
- The model weights are **not** part of this repository or the image. They are under the
  [Mistral 5 Ecosystem Open-Weight License](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/LICENSE.md).

Not affiliated with Mistral AI or NVIDIA.
