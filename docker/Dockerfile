FROM nvcr.io/nvidia/pytorch:25.03-py3

ARG HOST_UID=1017
ARG HOST_GID=1018

# Reuse the already-present NGC CUDA/PyTorch/FlashAttention stack. All added
# Python packages live in /persistent/venv on /home, not in Docker layers.
RUN groupadd --gid ${HOST_GID} vla && \
    useradd --uid ${HOST_UID} --gid ${HOST_GID} \
        --create-home --shell /bin/bash vla

ENV PATH=/persistent/envs/vla-jepa/bin:/persistent/bin:/usr/local/lib/python3.12/dist-packages/torch_tensorrt/bin:/usr/local/nvidia/bin:/usr/local/cuda/bin:/usr/local/mpi/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:/usr/local/ucx/bin:/opt/amazon/efa/bin:/opt/tensorrt/bin
ENV PYTHONPATH=/workspace/VLA-JEPA:${PYTHONPATH}
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

USER vla
WORKDIR /workspace/VLA-JEPA

CMD ["bash", "-lc", "sleep infinity"]
