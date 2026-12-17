# syntax=docker/dockerfile:1.7
# Mistral 5 NemoChonk on NVIDIA GB10 (DGX Spark / ASUS Ascent GX10: SM121, aarch64),
# using Mistral's vLLM fork. Same route as the fork's "precompiled" install: the
# compiled vLLM ops of the fork's base commit, with the fork's Python code on top.

# Base: the official vLLM nightly for the fork's upstream base commit (has arm64).
ARG VLLM_BASE_COMMIT=5443de9e975463966b139b7d0432f074b3f0cfc2
FROM vllm/vllm-openai:nightly-${VLLM_BASE_COMMIT}

# Mistral's fork, pinned.
ARG FORK_COMMIT=16916ca8d880553d3fa46e40715654c1b6d2f2c3
ADD https://github.com/mistral/Mistral5-NemoChonk-Preview.git#${FORK_COMMIT} /tmp/fork

# The fork's extra pins (mistral_common 2.x for tekken v15, humming, flashinfer).
# torch==2.14.0 is already satisfied by the base image's 2.14.0+cu132.
RUN pip install --no-cache-dir -r /tmp/fork/requirements/common.txt -r /tmp/fork/requirements/cuda.txt \
 && python3 -c "import torch; assert torch.__version__.startswith('2.14.0'), torch.__version__"

# Overlay the fork's Python package; keeps the base image's compiled .so files.
RUN VLLM_DIR=$(python3 -c "import vllm,os;print(os.path.dirname(vllm.__file__))") \
 && cp -a /tmp/fork/vllm/. "$VLLM_DIR"/ && rm -rf /tmp/fork

# GB10 (SM12x) takes the Hopper/Triton routes: Humming MXFP4 experts, Triton sparse MQA.
COPY patch_gb10.py /tmp/patch_gb10.py
RUN python3 /tmp/patch_gb10.py && rm /tmp/patch_gb10.py \
 && python3 -c "import vllm.models.mistral.mistral_large5.nvidia.model"
