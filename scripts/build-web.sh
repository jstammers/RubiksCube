#!/bin/sh
# Build the web app into dist/, ready to be served by any static file host.
set -eu
cd "$(dirname "$0")/.."

# A Homebrew or distro cargo has no WebAssembly target, so prefer rustup's.
if [ -d "$HOME/.cargo/bin" ]; then
    PATH="$HOME/.cargo/bin:$PATH"
fi
command -v wasm-pack >/dev/null || {
    echo "wasm-pack is needed: cargo install wasm-pack" >&2
    exit 1
}

wasm-pack build crates/rubiks-wasm --release --target web --no-typescript --no-pack \
    --out-dir "$PWD/target/web-pkg"

rm -rf dist
mkdir -p dist/pkg
cp -R web/. dist/
cp target/web-pkg/rubiks_wasm.js target/web-pkg/rubiks_wasm_bg.wasm dist/pkg/
echo "Built dist/ ($(du -sh dist | cut -f1))"
