#!/usr/bin/env bash
# Clone esparano/GalconModVault (Sparky v1.6, Waffle3z-GA, EsparanBot v0.2) into external/ (gitignored).
set -euo pipefail
cd "$(dirname "$0")/.."
if [ -d external/GalconModVault/.git ]; then
  git -C external/GalconModVault pull --ff-only
else
  mkdir -p external
  git clone --depth 1 https://github.com/esparano/GalconModVault external/GalconModVault
fi
command -v lua5.3 >/dev/null || command -v lua >/dev/null || echo "WARNING: lua5.3 not on PATH (e.g. apt-get install lua5.3); Lua boss bots will be skipped." >&2
