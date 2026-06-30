# GPU + async-IO 1M prototype — build/run environment.
# CUDA 12.4 devel (nvcc + gcc) on Ubuntu 22.04; driver 595 on the host supports it.
FROM nvidia/cuda:12.4.1-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-pip \
    && rm -rf /var/lib/apt/lists/*

# numpy for IO, faiss-cpu to build the IVF-PQ index + exact ground truth.
RUN pip3 install --no-cache-dir numpy==1.26.4 faiss-cpu==1.8.0 packaging

WORKDIR /work
