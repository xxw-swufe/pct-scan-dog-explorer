#!/usr/bin/env bash
set -e

# Target architecture: default linux/arm64 for RK3588, or linux/amd64 for PC testing
PLATFORM="${1:-linux/arm64}"
IMAGE_TAG="dog_explorer:humble-${PLATFORM//\//-}"

echo "=========================================================="
echo "Building Docker image: ${IMAGE_TAG} (Platform: ${PLATFORM})"
echo "=========================================================="

if [[ "${PLATFORM}" == "linux/arm64" ]]; then
    # Ensure QEMU multi-arch emulation is enabled if building on x86_64 PC
    if ! docker buildx inspect default | grep -q "linux/arm64"; then
        echo "Registering QEMU binfmt for cross-platform arm64 build..."
        docker run --privileged --rm tonistiigi/binfmt --install all || true
    fi
    docker buildx build --platform linux/arm64 -t "${IMAGE_TAG}" -f Dockerfile .
else
    docker build --platform linux/amd64 -t "${IMAGE_TAG}" -f Dockerfile .
fi

echo "Build complete: ${IMAGE_TAG}"
