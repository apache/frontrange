# syntax=docker/dockerfile:1.7

# Licensed to the Apache Software Foundation (ASF) under one
# or more contributor license agreements.  See the NOTICE file
# distributed with this work for additional information
# regarding copyright ownership.  The ASF licenses this file
# to you under the Apache License, Version 2.0 (the
# "License"); you may not use this file except in compliance
# with the License.  You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
# KIND, either express or implied.  See the License for the
# specific language governing permissions and limitations
# under the License.

# frontrange training image, two flavors from one file:
#
#   pascal  PyTorch cu126 wheels  Pascal (sm_60/61) and Volta (sm_70), up to Hopper
#   modern  PyTorch cu130 wheels  Turing (sm_75) through Blackwell; host driver >= 580
#
# Build from the repository root:
#   docker build -f docker/Dockerfile --build-arg FLAVOR=pascal -t frontrange:dev-pascal .
#   docker build -f docker/Dockerfile --build-arg FLAVOR=modern -t frontrange:dev-modern .
#
# PyTorch wheels bundle the CUDA runtime, cuBLAS and cuDNN, so the base is plain
# Ubuntu; the NVIDIA Container Toolkit supplies the driver at run time.

ARG FLAVOR=modern
ARG BASE_IMAGE=ubuntu:24.04

FROM ${BASE_IMAGE} AS flavor-pascal
ENV TP_FLAVOR=pascal \
    TP_TORCH_INDEX=https://download.pytorch.org/whl/cu126

FROM ${BASE_IMAGE} AS flavor-modern
ENV TP_FLAVOR=modern \
    TP_TORCH_INDEX=https://download.pytorch.org/whl/cu130

FROM flavor-${FLAVOR}

# 2.14 is the last PyTorch line with Pascal wheels (cu126); keep both flavors on
# the same line so they train identically. Override to move the modern image on.
ARG TORCH_VERSION=2.14.*
ARG VCS_REF=unknown
ARG VERSION=0.1.0

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:$PATH \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    HF_HOME=/hf \
    HF_HUB_DISABLE_TELEMETRY=1

RUN apt-get update \
 && apt-get install -y --no-install-recommends python3 python3-venv ca-certificates \
 && rm -rf /var/lib/apt/lists/* \
 && python3 -m venv /opt/venv \
 && pip install --upgrade pip

# Torch first, in its own layer: it is ~3 GB and changes far less often than the code.
RUN pip install "torch==${TORCH_VERSION}" --index-url "${TP_TORCH_INDEX}" \
 && python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'archs', torch.cuda.get_arch_list())"

WORKDIR /opt/frontrange
COPY . .
RUN pip install ".[test,datasets,provenance]" \
 && python -c "import torch, frontrange; assert torch.version.cuda, 'CPU torch was pulled in'; print('frontrange OK on torch', torch.__version__)"

# Writable places for an arbitrary --user uid: the HF cache and scratch.
RUN mkdir -p /hf /work && chmod 1777 /hf /work
WORKDIR /work

LABEL org.opencontainers.image.title="frontrange-${TP_FLAVOR}" \
      org.opencontainers.image.description="frontrange small-LM training (${TP_FLAVOR} GPUs)" \
      org.opencontainers.image.source="https://github.com/apache/frontrange" \
      org.opencontainers.image.licenses="Apache-2.0" \
      org.opencontainers.image.revision="${VCS_REF}" \
      org.opencontainers.image.version="${VERSION}-${TP_FLAVOR}"

CMD ["python", "-m", "frontrange", "--help"]
