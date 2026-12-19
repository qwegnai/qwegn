#!/usr/bin/env python3
"""Render Casks/qwegn.rb for qwegnai/homebrew-tap from a release version and DMG SHA-256."""
from __future__ import annotations

import argparse
import pathlib
import re
import sys

SEMVER_RE = re.compile(r"^\d+\.\d+\.\d+$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def parse_dmg_sha256(checksums_text: str, version: str) -> str:
    """Return the SHA-256 hex digest for Qwegn-<version>-macos-arm64.dmg."""
    expected_name = f"Qwegn-{version}-macos-arm64.dmg"
    for raw_line in checksums_text.splitlines():
        parts = raw_line.strip().split()
        if len(parts) >= 2 and parts[1].lstrip("*") == expected_name:
            digest = parts[0].lower()
            if not SHA256_RE.match(digest):
                raise ValueError(f"Invalid SHA-256 digest for {expected_name}: {parts[0]!r}")
            return digest
    raise ValueError(f"Missing checksum entry for {expected_name}")


def render_cask(version: str, sha256: str) -> str:
    """Render a strict-audit-clean Homebrew Cask definition for Qwegn."""
    clean_version = version.lstrip("v")
    if not SEMVER_RE.match(clean_version):
        raise ValueError(f"Invalid semantic version: {version!r}")
    clean_sha = sha256.strip().lower()
    if not SHA256_RE.match(clean_sha):
        raise ValueError(f"Invalid SHA-256 digest: {sha256!r}")
    return (
        'cask "qwegn" do\n'
        f'  version "{clean_version}"\n'
        f'  sha256 "{clean_sha}"\n'
        "\n"
        '  url "https://github.com/qwegnai/qwegn/releases/download/v#{version}/Qwegn-#{version}-macos-arm64.dmg"\n'
        '  name "Qwegn"\n'
        '  desc "Native Apple Silicon LLM, VLM, and System-1 inference engine"\n'
        '  homepage "https://qwegn.app/"\n'
        "\n"
        "  livecheck do\n"
        "    url :url\n"
        "    strategy :github_latest\n"
        "  end\n"
        "\n"
        "  auto_updates true\n"
        "  depends_on arch: :arm64\n"
        "  depends_on macos: :tahoe\n"
        "\n"
        '  app "Qwegn.app"\n'
        '  binary "#{appdir}/Qwegn.app/Contents/MacOS/qwg"\n'
        '  binary "#{appdir}/Qwegn.app/Contents/MacOS/qwg-agent"\n'
        "\n"
        '  uninstall quit: "ai.qwegn.menu"\n'
        "\n"
        "  zap trash: [\n"
        '    "~/Library/Application Support/Qwegn",\n'
        '    "~/Library/Preferences/ai.qwegn.menu.plist",\n'
        "  ]\n"
        "end\n"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Render Homebrew Cask for Qwegn.")
    parser.add_argument("--version", required=True, help="Release version (X.Y.Z or vX.Y.Z)")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--sha256", help="SHA-256 hex digest of Qwegn-<version>-macos-arm64.dmg")
    group.add_argument("--checksums", type=pathlib.Path, help="Path to SHA256SUMS.txt")
    parser.add_argument("--output", type=pathlib.Path, help="Write cask to path (default: stdout)")
    args = parser.parse_args(argv)

    version = args.version.lstrip("v")
    digest = (
        parse_dmg_sha256(args.checksums.read_text(encoding="utf-8"), version)
        if args.checksums is not None
        else args.sha256
    )
    rendered = render_cask(version, digest)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    else:
        sys.stdout.write(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
