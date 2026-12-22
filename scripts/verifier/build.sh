#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
IMAGE_NAME="basilica/verifier"
IMAGE_TAG="latest"
EXTRACT_BINARY=true
BUILD_IMAGE=true
RELEASE_MODE=true
FEATURES=""
VERITAS_BINARIES_DIR=""

while [[ $# -gt 0 ]]; do
    case $1 in
        --image-name)
            IMAGE_NAME="$2"
            shift 2
            ;;
        --image-tag)
            IMAGE_TAG="$2"
            shift 2
            ;;
        --no-extract)
            EXTRACT_BINARY=false
            shift
            ;;
        --no-image)
            BUILD_IMAGE=false
            shift
            ;;
        --debug)
            RELEASE_MODE=false
            shift
            ;;
        --features)
            FEATURES="$2"
            shift 2
            ;;
        --veritas-binaries)
            VERITAS_BINARIES_DIR="$2"
            shift 2
            ;;
        --help)
            echo "Usage: $0 [--image-name NAME] [--image-tag TAG] [--no-extract] [--no-image] [--debug] [--features FEATURES] [--veritas-binaries DIR]"
            echo ""
            echo "Options:"
            echo "  --image-name NAME         Docker image name (default: basilica/verifier)"
            echo "  --image-tag TAG           Docker image tag (default: latest)"
            echo "  --no-extract              Don't extract binary to local filesystem"
            echo "  --no-image                Skip Docker image creation"
            echo "  --debug                   Build in debug mode"
            echo "  --features FEATURES       Additional cargo features to enable"
            echo "  --veritas-binaries DIR    Directory with basilica-veritas-verifier, basilica-veritas-executor and SHA256SUMS"
            echo "  --help                    Show this help message"
            exit 0
            ;;
        *)
            echo "Unknown option: $1"
            echo "Use --help for usage information"
            exit 1
            ;;
    esac
done

if [[ -n "$VERITAS_BINARIES_DIR" ]]; then
    if [[ ! -d "$VERITAS_BINARIES_DIR" ]]; then
        echo "Error: Veritas binaries directory does not exist: $VERITAS_BINARIES_DIR" >&2
        exit 1
    fi
    VERITAS_BINARIES_DIR="$(cd "$VERITAS_BINARIES_DIR" && pwd -P)"
fi

cd "$PROJECT_ROOT"

# Veritas binaries come from a release build only (--veritas-binaries DIR holding
# basilica-veritas-verifier, basilica-veritas-executor and SHA256SUMS). They are
# verified here, then copied into the Docker context's bin/, where the
# Dockerfile verifies them again. Without them the image is built without
# Veritas and refuses verification until the binaries are staged.
STAGED_INPUT=./bin
rm -f "$STAGED_INPUT/basilica-veritas-verifier" "$STAGED_INPUT/basilica-veritas-executor" "$STAGED_INPUT/SHA256SUMS"
if [[ "$BUILD_IMAGE" == true ]]; then
    if [[ -n "$VERITAS_BINARIES_DIR" ]]; then
        verify_dir="$(mktemp -d)"
        trap 'rm -rf "$verify_dir"' EXIT
        ./scripts/verifier/stage-veritas.sh --destination "$verify_dir" \
            --source-dir "$VERITAS_BINARIES_DIR"
        mkdir -p "$STAGED_INPUT"
        cp "$VERITAS_BINARIES_DIR/basilica-veritas-verifier" \
           "$VERITAS_BINARIES_DIR/basilica-veritas-executor" \
           "$VERITAS_BINARIES_DIR/SHA256SUMS" "$STAGED_INPUT/"
    else
        echo "Warning: no --veritas-binaries given; the image will refuse verification (veritas_failed)" >&2
    fi
fi

if [[ "$RELEASE_MODE" == "true" ]]; then
    BUILD_ARGS=(--build-arg BUILD_MODE=release)
else
    BUILD_ARGS=(--build-arg BUILD_MODE=debug)
fi

if [[ -n "$FEATURES" ]]; then
    BUILD_ARGS+=(--build-arg "FEATURES=$FEATURES")
fi


if [[ "$BUILD_IMAGE" == "true" ]]; then
    echo "Building Docker image: $IMAGE_NAME:$IMAGE_TAG"

    docker build \
        --platform linux/amd64 \
        "${BUILD_ARGS[@]}" \
        -f scripts/verifier/Dockerfile \
        -t "$IMAGE_NAME:$IMAGE_TAG" \
        .
    echo "Docker image built successfully"
fi

if [[ "$EXTRACT_BINARY" == "true" ]]; then
    echo "Extracting verifier binary..."
    container_id=$(docker create "$IMAGE_NAME:$IMAGE_TAG")
    docker cp "$container_id:/usr/local/bin/basilica-verifier" ./basilica-verifier
    docker rm "$container_id"
    chmod +x ./basilica-verifier
    echo "Binary extracted to: ./basilica-verifier"
fi

echo "Build completed successfully!"
