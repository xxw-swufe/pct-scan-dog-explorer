#!/usr/bin/env bash
set -e

# Run the Humble container with workspace mounted
WS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PLATFORM="${1:-linux/amd64}"
IMAGE_TAG="dog_explorer:humble-${PLATFORM//\//-}"

# If image not found locally, fallback to existing local nav3d/humble-dev:1.0 for testing
if ! docker image inspect "${IMAGE_TAG}" >/dev/null 2>&1; then
    if docker image inspect "nav3d/humble-dev:1.0" >/dev/null 2>&1; then
        echo "Note: ${IMAGE_TAG} not found, using verified local container 'nav3d/humble-dev:1.0'."
        IMAGE_TAG="nav3d/humble-dev:1.0"
    else
        echo "Error: ${IMAGE_TAG} not found. Please run ./build_image.sh first."
        exit 1
    fi
fi

echo "Starting container with workspace mounted from ${WS_DIR}..."

docker run -it --rm \
    --net=host \
    --ipc=host \
    -v "${WS_DIR}:/ws" \
    -w /ws \
    "${IMAGE_TAG}" \
    bash
