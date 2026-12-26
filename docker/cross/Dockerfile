# Cross toolchain for Track A: builds static arm64 (Octeon CN10K, Neoverse N2) binaries on an x86 host.
#   docker build -t tracka-cross docker/cross/
#   docker run --rm -u $(id -u):$(id -g) -e HOME=/tmp -v $PWD:/work -w /work tracka-cross ./cross_build.sh
FROM ubuntu:24.04
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        gcc-aarch64-linux-gnu g++-aarch64-linux-gnu libc6-dev-arm64-cross binutils-aarch64-linux-gnu \
        meson ninja-build pkg-config python3 python3-pyelftools git ca-certificates file qemu-user \
    && rm -rf /var/lib/apt/lists/*
# git refuses to work in a repository owned by another uid (the mounted /work) without this
RUN git config --system --add safe.directory '*'
WORKDIR /work
