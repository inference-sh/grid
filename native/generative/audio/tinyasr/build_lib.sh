#!/bin/sh
# Rebuilds libtinyasr.bin (a shared library; not named .so because packaging skips *.so) from the pinned upstream commit (needs cargo + gcc on x86_64 Linux).
# The Rust library picks its SIMD kernels (AVX2/AVX-512 VNNI/...) at run time, so the x86-64 baseline build runs anywhere.
set -eu
COMMIT=82df8aaa266baacd80f54f80459028dd24e55b31
DIR=$(cd "$(dirname "$0")" && pwd)
SRC=$(mktemp -d)
git clone -q https://github.com/dkaraush/tinyasr "$SRC"
git -C "$SRC" checkout -q "$COMMIT"
cargo build --release --features c-api --manifest-path "$SRC/Cargo.toml"
printf '{ global: tinyasr_*; tinylid_*; local: *; };\n' > "$SRC/exports.map"
gcc -shared -o "$DIR/libtinyasr.bin" -Wl,--whole-archive "$SRC/target/release/libtinyasr.a" -Wl,--no-whole-archive \
    -Wl,--version-script="$SRC/exports.map" -Wl,--gc-sections -s -lpthread -ldl -lm
cp "$SRC/models.json" "$DIR/models.json"
