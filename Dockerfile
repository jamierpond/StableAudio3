FROM ubuntu:24.04 AS builder

ARG DEBIAN_FRONTEND=noninteractive
ARG CMAKE_VERSION=3.31.6

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        build-essential \
        ca-certificates \
        curl \
        git \
        libcurl4-openssl-dev \
        libdecor-0-dev \
        libfontconfig-dev \
        libfreetype-dev \
        libharfbuzz-dev \
        libvulkan1 \
        libwayland-bin \
        libwayland-dev \
        libxcb-cursor-dev \
        libxcb-icccm4-dev \
        libxcb-randr0-dev \
        libxcb-xfixes0-dev \
        libxcb-xinput-dev \
        libxcb-xkb-dev \
        libxcb1-dev \
        libxkbcommon-dev \
        libxkbcommon-x11-dev \
        ninja-build \
        pkg-config \
        wayland-protocols \
    && rm -rf /var/lib/apt/lists/* \
    && ARCH="$(uname -m)" \
    && curl -fsSL "https://github.com/Kitware/CMake/releases/download/v${CMAKE_VERSION}/cmake-${CMAKE_VERSION}-linux-${ARCH}.tar.gz" \
        | tar -xz --strip-components=1 -C /usr/local

ENV LANG=C.UTF-8 LC_ALL=C.UTF-8

WORKDIR /src
COPY . /src

RUN cmake -G Ninja -B /src/build \
        -DCMAKE_BUILD_TYPE=Release \
        -DEACP_UNITY_BUILD=OFF \
        -DEACP_BUILD_WEBVIEW=OFF \
        -DSA3_ENABLE_TESTS=OFF \
    && cmake --build /src/build --target Sa3Http

FROM ubuntu:24.04 AS runtime

ARG DEBIAN_FRONTEND=noninteractive

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
        libcurl4 \
        libdecor-0-0 \
        libvulkan1 \
        libwayland-client0 \
        libwayland-cursor0 \
        libxcb-cursor0 \
        libxcb-icccm4 \
        libxcb-randr0 \
        libxcb-xfixes0 \
        libxcb-xinput0 \
        libxcb-xkb1 \
        libxcb1 \
        libxkbcommon-x11-0 \
        libxkbcommon0 \
        mesa-vulkan-drivers \
    && rm -rf /var/lib/apt/lists/*

ENV LANG=C.UTF-8 LC_ALL=C.UTF-8
ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics

COPY --from=builder /src/build/Apps/Sa3Http/Sa3Http /usr/local/bin/Sa3Http

EXPOSE 8080

ENTRYPOINT ["/usr/local/bin/Sa3Http"]
CMD ["--bind", "any", "--port", "8080", "--model", "small", "--checkpoint-dir", "/models/small"]
