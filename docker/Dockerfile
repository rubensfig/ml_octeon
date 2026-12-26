# Marvell DAO - Machine Learning: TVM compiler framework + MMLC binaries
# Follows sections 10.2.1 - 10.2.3 of:
# https://marvellembeddedprocessors.github.io/dao/guides/dao-devel/applications/machine-learning.html
#
# Build:  docker build -t mrvl-tvm .
# Run:    docker run -it --rm -v $PWD/models:/work mrvl-tvm

FROM ubuntu:22.04

ARG DEBIAN_FRONTEND=noninteractive
ARG CMAKE_VERSION=3.27.8
ARG LLVM_VERSION=15
ARG TVM_REPO=https://github.com/MarvellEmbeddedProcessors/tvm.git
ARG TVM_BRANCH=master
ARG ML_TOOLS_REPO=https://github.com/MarvellEmbeddedProcessors/MarvellMLTools.git

# 10.2.1.5 Build variables
ENV INSTALL_PREFIX_HOST=/opt/mrvl/host \
    TVM_SOURCE_DIR=/opt/mrvl/src/tvm \
    ML_TOOLS_DIR=/opt/mrvl/src/MarvellMLTools \
    VENV_DIR=/opt/tvm-venv

# Base packages + 10.2.1.4 AArch64 cross toolchain
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential g++-aarch64-linux-gnu \
        git git-lfs ca-certificates wget curl gnupg \
        python3 python3-dev python3-venv python3-pip \
        lsb-release software-properties-common \
        libtinfo-dev zlib1g-dev libedit-dev libxml2-dev libzstd-dev \
    && rm -rf /var/lib/apt/lists/*

# 10.2.1.1 CMake (built from source, OpenSSL off)
RUN mkdir -p /tmp/cmake && cd /tmp/cmake \
    && wget -q https://github.com/Kitware/CMake/releases/download/v${CMAKE_VERSION}/cmake-${CMAKE_VERSION}.tar.gz \
    && tar xzf cmake-${CMAKE_VERSION}.tar.gz \
    && cd cmake-${CMAKE_VERSION} \
    && ./bootstrap --prefix=${INSTALL_PREFIX_HOST} --parallel=$(nproc) -- -DCMAKE_USE_OPENSSL=OFF \
    && make -j"$(nproc)" && make install \
    && ln -sf ${INSTALL_PREFIX_HOST}/share/cmake-${CMAKE_VERSION%.*} /usr/share/cmake-${CMAKE_VERSION%.*} \
    && rm -rf /tmp/cmake

# 10.2.1.2 LLVM 15 (apt.llvm.org + toolchain PPA, as in the guide)
RUN wget -qO- https://apt.llvm.org/llvm-snapshot.gpg.key | gpg --dearmor -o /etc/apt/trusted.gpg.d/apt.llvm.org.gpg \
    && echo "deb http://apt.llvm.org/$(lsb_release -cs)/ llvm-toolchain-$(lsb_release -cs)-${LLVM_VERSION} main" \
         > /etc/apt/sources.list.d/llvm-${LLVM_VERSION}.list \
    && add-apt-repository -y ppa:ubuntu-toolchain-r/test \
    && apt-get update && apt-get install -y --no-install-recommends llvm-${LLVM_VERSION}-dev \
    && rm -rf /var/lib/apt/lists/*

# 10.2.1.6 Base environment (+ venv on PATH so every later step uses it)
ENV PATH=${VENV_DIR}/bin:${INSTALL_PREFIX_HOST}/bin:${PATH} \
    LD_LIBRARY_PATH=${INSTALL_PREFIX_HOST}/lib

# 10.2.1.3 Python environment for TVM
RUN python3 -m venv ${VENV_DIR} \
    && printf '%s\n' \
        attrs==23.2.0 \
        cloudpickle==2.2.1 \
        decorator==5.1.1 \
        ml-dtypes==0.5.1 \
        numpy==1.25.0 \
        onnx==1.16.1 \
        onnxruntime==1.20.0 \
        graphviz==0.20.1 \
        protobuf==4.21.12 \
        psutil==5.9.7 \
        pybind11==2.11.1 \
        scipy==1.11.4 \
        tornado==6.2 \
        typing_extensions==4.9.0 \
        > /opt/requirements.txt \
    && python -m pip install --no-cache-dir --upgrade pip wheel setuptools \
    && python -m pip install --no-cache-dir -r /opt/requirements.txt

# 10.2.2 Clone and build TVM (Marvell fork, USE_MRVL=ON)
RUN git clone --branch ${TVM_BRANCH} ${TVM_REPO} ${TVM_SOURCE_DIR} \
    && cd ${TVM_SOURCE_DIR} && git submodule update --init --recursive \
    && cmake -S ${TVM_SOURCE_DIR} -B ${TVM_SOURCE_DIR}/build-x86_64 \
         -DCMAKE_INSTALL_PREFIX=${INSTALL_PREFIX_HOST} \
         -DUSE_MRVL=ON \
         -DUSE_LIBBACKTRACE=AUTO \
         -DUSE_LLVM=llvm-config-${LLVM_VERSION} \
         -DSUMMARIZE=ON \
    && make -C ${TVM_SOURCE_DIR}/build-x86_64 -j"$(nproc)" \
    && make -C ${TVM_SOURCE_DIR}/build-x86_64 install \
    && cd ${TVM_SOURCE_DIR}/python && python setup.py install \
    && mkdir -p ${INSTALL_PREFIX_HOST}/share/tvm \
    && cp -r ${TVM_SOURCE_DIR}/configs ${INSTALL_PREFIX_HOST}/share/tvm/

# 10.2.3 MMLC binaries (Marvell ML compiler)
RUN git clone ${ML_TOOLS_REPO} ${ML_TOOLS_DIR} \
    && cd ${ML_TOOLS_DIR} && (git lfs pull || true) \
    && mkdir -p ${INSTALL_PREFIX_HOST}/bin \
    && cp -r ${ML_TOOLS_DIR}/bin/* ${INSTALL_PREFIX_HOST}/bin/

# Quick sanity check
RUN python -c "import tvm; print('TVM', tvm.__version__); print(tvm.support.libinfo().get('USE_MRVL'))"

WORKDIR /work
CMD ["/bin/bash"]
