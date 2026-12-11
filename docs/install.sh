#!/bin/sh
# One-line installer for voxcpm (Apple Silicon macOS 12.0+, M1–M5)
# Usage:
#   curl -fsSL https://tyrchen.github.io/voxcpm-rs/install.sh | sh
# Optional env vars:
#   VOXCPM_VERSION=v0.3.1            Install a specific release tag (default: latest)
#   VOXCPM_INSTALL_DIR=~/.local/bin  Destination directory (default: ~/.local/bin)

set -eu

REPO="tyrchen/voxcpm-rs"
INSTALL_DIR="${VOXCPM_INSTALL_DIR:-$HOME/.local/bin}"

OS="$(uname -s)"
ARCH="$(uname -m)"
if [ "$OS" != "Darwin" ] || [ "$ARCH" != "arm64" ]; then
  echo "error: voxcpm requires Apple Silicon macOS (Darwin arm64), detected ${OS} ${ARCH}." >&2
  exit 1
fi

MACOS_VER="$(sw_vers -productVersion 2>/dev/null || echo "14.0")"
MACOS_MAJOR="$(echo "$MACOS_VER" | cut -d. -f1)"
CHIP="$(sysctl -n machdep.cpu.brand_string 2>/dev/null || echo "Apple Silicon")"

if [ "${MACOS_MAJOR:-0}" -lt 12 ]; then
  echo "error: voxcpm requires macOS 12.0 (Monterey) or later, detected macOS ${MACOS_VER}." >&2
  exit 1
fi

EXPECTED_TIER="Metal 3.1 (simdgroup_matrix + native BF16)"
case "$CHIP" in
  *"Apple M5"*|*"Apple M6"*|*"Apple M7"*)
    if [ "${MACOS_MAJOR:-0}" -ge 26 ]; then
      EXPECTED_TIER="Metal 4.0 NAX"
    fi
    ;;
esac
if [ "${MACOS_MAJOR:-0}" -lt 14 ]; then
  EXPECTED_TIER="Metal 2.4 (macOS 12/13 compat + simdgroup_matrix)"
fi

if [ -n "${VOXCPM_VERSION:-}" ]; then
  TAG="$VOXCPM_VERSION"
else
  TAG="$(curl -fsSL "https://api.github.com/repos/${REPO}/releases/latest" \
    | sed -n 's/.*"tag_name"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' \
    | head -n 1)"
  if [ -z "$TAG" ]; then
    echo "error: failed to resolve latest release tag from GitHub." >&2
    exit 1
  fi
fi

PKG="voxcpm-${TAG}-aarch64-apple-darwin"
BASE_URL="https://github.com/${REPO}/releases/download/${TAG}"
TAR_URL="${BASE_URL}/${PKG}.tar.gz"
SHA_URL="${BASE_URL}/${PKG}.tar.gz.sha256"

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

echo "Detected : ${CHIP}, macOS ${MACOS_VER}"
echo "Metal    : ${EXPECTED_TIER} (embedded in single universal binary)"
echo "Fetching : voxcpm ${TAG} (${PKG}.tar.gz)..."
curl -fL --progress-bar "$TAR_URL" -o "${TMP_DIR}/${PKG}.tar.gz"
curl -fsSL "$SHA_URL" -o "${TMP_DIR}/${PKG}.tar.gz.sha256"

echo "Verifying SHA-256 checksum..."
(cd "$TMP_DIR" && shasum -a 256 -c "${PKG}.tar.gz.sha256")

echo "Installing to ${INSTALL_DIR}..."
mkdir -p "$INSTALL_DIR"
tar -xzf "${TMP_DIR}/${PKG}.tar.gz" -C "$TMP_DIR"

cp "${TMP_DIR}/${PKG}/voxcpm" "${INSTALL_DIR}/voxcpm"
chmod +x "${INSTALL_DIR}/voxcpm"
xattr -dr com.apple.quarantine "${INSTALL_DIR}/voxcpm" 2>/dev/null || true

if command -v codesign >/dev/null 2>&1; then
  codesign --verify --deep --strict "${INSTALL_DIR}/voxcpm" >/dev/null 2>&1 \
    && echo "Verified Apple Developer ID code signature." \
    || echo "note: signature verification skipped or unsigned build."
fi

echo ""
echo "Installed: $("${INSTALL_DIR}/voxcpm" --version)"
echo "Location : ${INSTALL_DIR}/voxcpm"
echo ""
"${INSTALL_DIR}/voxcpm" info || true

case ":${PATH}:" in
  *":${INSTALL_DIR}:"*) ;;
  *)
    echo ""
    echo "Add ${INSTALL_DIR} to your PATH if not already present:"
    echo "  # zsh / bash:"
    echo "  export PATH=\"${INSTALL_DIR}:\$PATH\""
    echo "  # nushell:"
    echo "  \$env.PATH = (\$env.PATH | prepend \"${INSTALL_DIR}\")"
    ;;
esac

echo ""
echo "Quick start (auto-downloads VoxCPM2-8bit on first run):"
echo "  voxcpm speak \"Hello from VoxCPM2 on native Apple Metal!\" --stream --play"
echo "  voxcpm daemon start && open http://127.0.0.1:8080/"
