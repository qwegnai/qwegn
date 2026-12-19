#!/usr/bin/env bash
# build_dmg.sh — Build Qwegn-<version>-macos-arm64.dmg drag-and-drop installer.
# Stages Qwegn.app + /Applications symlink into a compressed UDZO disk image,
# optionally signing and notarizing when Apple Developer ID credentials are set.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

OUT_DIR="$ROOT/dist"
APP_IDENTITY="${APPLE_DEVELOPER_ID_APP:-${QWG_SIGN_IDENTITY:--}}"
NOTARY_PROFILE="${QWG_NOTARY_PROFILE:-}"
APPLE_ID="${APPLE_ID:-}"
APPLE_TEAM_ID="${APPLE_TEAM_ID:-}"
APPLE_APP_PASSWORD="${APPLE_APP_SPECIFIC_PASSWORD:-}"
SKIP_BUILD=0
VERSION=""
AGENT_BIN="${QWG_AGENT_BIN:-}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --output)
      [[ $# -ge 2 && -n "$2" ]] || { echo "build_dmg.sh: --output needs a directory" >&2; exit 2; }
      OUT_DIR="$2"
      shift 2
      ;;
    --app-identity)
      [[ $# -ge 2 && -n "$2" ]] || { echo "build_dmg.sh: --app-identity needs a value" >&2; exit 2; }
      APP_IDENTITY="$2"
      shift 2
      ;;
    --notary-profile)
      [[ $# -ge 2 && -n "$2" ]] || { echo "build_dmg.sh: --notary-profile needs a value" >&2; exit 2; }
      NOTARY_PROFILE="$2"
      shift 2
      ;;
    --version)
      [[ $# -ge 2 && -n "$2" ]] || { echo "build_dmg.sh: --version needs a value" >&2; exit 2; }
      VERSION="$2"
      shift 2
      ;;
    --skip-build)
      SKIP_BUILD=1
      shift
      ;;
    --agent-bin)
      [[ $# -ge 2 && -n "$2" ]] || { echo "build_dmg.sh: --agent-bin needs a path" >&2; exit 2; }
      AGENT_BIN="$2"
      shift 2
      ;;
    *)
      echo "Usage: $0 [--output DIR] [--app-identity ID] [--notary-profile PROFILE] [--version X.Y.Z] [--agent-bin PATH] [--skip-build]" >&2
      exit 2
      ;;
  esac
done

[[ "$(uname -m)" == "arm64" ]] || { echo "build_dmg.sh: must build on Apple Silicon (arm64)" >&2; exit 1; }

if [[ -z "$VERSION" ]]; then
  VERSION="$(sed -n 's/.*static let current: String = "\([^"]*\)".*/\1/p' Sources/Foundation/QWCore/QWVersion.swift)"
fi
VERSION="${VERSION#v}"
[[ "$VERSION" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] || { echo "build_dmg.sh: invalid version '$VERSION'" >&2; exit 1; }

if [[ $SKIP_BUILD -eq 0 ]]; then
  ./Scripts/build_metallib.sh >/dev/null
  swift build -c release --product qwg
  swift build -c release --product qwg-menu
  swift build -c release --product qwg-smc-helper
fi

mkdir -p "$OUT_DIR"
OUT_DIR="$(cd "$OUT_DIR" && pwd -P)"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

STAGE="$WORK/dmgroot"
mkdir -p "$STAGE"
BUILD_APP_ARGS=(--skip-build --version "$VERSION" --identity "$APP_IDENTITY" --output "$STAGE")
if [[ -n "$AGENT_BIN" ]]; then
  BUILD_APP_ARGS+=(--agent-bin "$AGENT_BIN")
fi
./Scripts/build_app.sh "${BUILD_APP_ARGS[@]}" >/dev/null
ln -s /Applications "$STAGE/Applications"

DMG_NAME="Qwegn-${VERSION}-macos-arm64.dmg"
FINAL_DMG="$OUT_DIR/$DMG_NAME"
rm -f "$FINAL_DMG"

/usr/bin/hdiutil create \
  -volname "Qwegn ${VERSION}" \
  -srcfolder "$STAGE" \
  -ov \
  -format UDZO \
  "$FINAL_DMG" >/dev/null

if [[ "$APP_IDENTITY" != "-" ]]; then
  /usr/bin/codesign --force --sign "$APP_IDENTITY" --timestamp "$FINAL_DMG"
  if [[ -n "$NOTARY_PROFILE" ]]; then
    xcrun notarytool submit "$FINAL_DMG" --keychain-profile "$NOTARY_PROFILE" --wait
    xcrun stapler staple "$FINAL_DMG"
    xcrun stapler validate "$FINAL_DMG"
  elif [[ -n "$APPLE_ID" && -n "$APPLE_TEAM_ID" && -n "$APPLE_APP_PASSWORD" ]]; then
    xcrun notarytool submit "$FINAL_DMG" \
      --apple-id "$APPLE_ID" \
      --team-id "$APPLE_TEAM_ID" \
      --password "$APPLE_APP_PASSWORD" \
      --wait
    xcrun stapler staple "$FINAL_DMG"
    xcrun stapler validate "$FINAL_DMG"
  fi
fi

echo "Built: $FINAL_DMG"
