#!/usr/bin/env bash
# Build the two patched wheels in whl/ that requirements.txt installs, so the app's install step
# does what the Flint kit's install.sh did in setup() (INF-1522: under the engine's install_mode
# enforce the venv is read-only once installed, and setup() can no longer pip install or patch it).
#
#   bash build_wheels.sh            # writes whl/*.whl and prints their sha256
#
# Inputs, each checked against its sha256 before use:
# - sglang 0.5.20, cp312 x86_64, from PyPI;
# - the kit's fa4-learned-sink-fix.patch and flint_sglang-0.1.4 wheel from RecursiveSI/flint at
#   REVISION (inference.py), the files the kit's install.sh read.
#
# Outputs:
# - sglang-0.5.20+flint1: the kit's FA4 learned-sink fix applied to SGLang's vendored FA4 SM100
#   kernel (0.5.20 moved it to kernels/ops/attention/flash_attn/cute/), and its FlashInfer pin moved
#   to the kit's: flashinfer_python[cu13] 0.6.18 -> 0.6.16.post1. The kit force-reinstalled it with
#   --no-deps over SGLang's pin, which no requirements file can say; moving the pin lets one
#   resolve install it. The kit also forced apache-tvm-ffi 0.1.12 over 0.1.11; SGLang 0.5.20,
#   sgl-deep-gemm 0.2.0 and tilelang 0.1.12 all pin 0.1.11 or below, so 0.1.11 stays.
# - flint_sglang-0.1.4+inf1: the kit's wheel with our SGLang 0.5.20 port of model.py
#   (flint_sglang-sglang-0.5.20.patch).
#
# Re-run after moving sglang, REVISION or a patch, then update requirements.txt's paths and
# requirements.txt.compiled / requirements.lock. SOURCE_DATE_EPOCH makes the zips reproducible:
# the same inputs give the same sha256.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="$HERE/whl"
REVISION=2a247be0c0aec895ccb0ac7ca92229ec6df37288
KIT="https://huggingface.co/RecursiveSI/flint/resolve/$REVISION/sglang"

SGLANG_WHL=sglang-0.5.20-cp312-cp312-manylinux_2_34_x86_64.whl
SGLANG_SHA=ffaced7e91c3536c63077b16b08210b5c1a2f362418e9841a8767d5e019cf08a
FA4_PATCH_SHA=b8e3a13333f8ac1a2048ab530741494a2727ba6c60bf25a05a40fe02f868c00b
FLINT_WHL=flint_sglang-0.1.4-py3-none-any.whl
FLINT_SHA=f9d1ba4ec8ddfb1d09d386e7995f56732431066587a73e0fb458d80de6e605cb

# The FA4 kernel before and after the kit's patch (the kit's install.sh hashes, 0.5.20 layout).
KERNEL_SHA=37e40dbaae7d22c87210c4e0541790e9ace2d66e469259faf5b299f746403dfd
KERNEL_PATCHED_SHA=9e2e4032f7d75a83c204c9f2523906290e918aef6ffa68305cf91370b081871a
# flint_sglang's model.py before and after our port.
MODEL_SHA=948d721be04e0af086021a1d26bd9a7620d2313bf09442739bebbebcf6cb9bf3
MODEL_PATCHED_SHA=f165d27d1a9047e692d9a4360bfe6e3b2836903781ea8cf80141a87604247d5a

export SOURCE_DATE_EPOCH=1767225600  # 2026-01-01T00:00:00Z
WHEEL=(uvx --quiet --from wheel==0.45.1 wheel)

work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

fetch() { # url file sha256
  curl -fsSL -o "$work/$2" "$1"
  echo "$3  $work/$2" | sha256sum -c --quiet -
}
check() { # file sha256
  echo "$2  $1" | sha256sum -c --quiet -
}

retag() { # METADATA, then old/new whole-line pairs; each old line must occur exactly once
  python3 - "$@" <<'EOF'
import sys
p, pairs = sys.argv[1], sys.argv[2:]
s = open(p, encoding="utf-8").read()
for old, new in zip(pairs[::2], pairs[1::2]):
    assert s.count(old + "\n") == 1, f"{p}: expected one {old!r}"
    s = s.replace(old + "\n", new + "\n")
open(p, "w", encoding="utf-8").write(s)
EOF
}

command -v patch >/dev/null || { echo "build_wheels.sh needs patch" >&2; exit 1; }

pypi_url() { # project version filename
  curl -fsSL "https://pypi.org/pypi/$1/$2/json" |
    python3 -c "import json,sys; print(next(u['url'] for u in json.load(sys.stdin)['urls'] if u['filename'] == sys.argv[1]))" "$3"
}
fetch "$(pypi_url sglang 0.5.20 "$SGLANG_WHL")" "$SGLANG_WHL" "$SGLANG_SHA"
fetch "$KIT/fa4-learned-sink-fix.patch" fa4.patch "$FA4_PATCH_SHA"
fetch "$KIT/$FLINT_WHL" "$FLINT_WHL" "$FLINT_SHA"

# sglang: patch the FA4 kernel, move the version and two pins, repack.
"${WHEEL[@]}" unpack -d "$work/u" "$work/$SGLANG_WHL" >/dev/null
src="$work/u/sglang-0.5.20"
kernel="$src/sglang/kernels/ops/attention/flash_attn/cute/flash_fwd_sm100.py"
check "$kernel" "$KERNEL_SHA"
patch --quiet --no-backup-if-mismatch "$kernel" < "$work/fa4.patch"
check "$kernel" "$KERNEL_PATCHED_SHA"
mv "$src/sglang-0.5.20.dist-info" "$src/sglang-0.5.20+flint1.dist-info"
meta="$src/sglang-0.5.20+flint1.dist-info/METADATA"
retag "$meta" "Version: 0.5.20" "Version: 0.5.20+flint1" \
  "Requires-Dist: flashinfer_python[cu13]==0.6.18" "Requires-Dist: flashinfer_python[cu13]==0.6.16.post1"

# flint_sglang: our 0.5.20 port of model.py, repack.
"${WHEEL[@]}" unpack -d "$work/f" "$work/$FLINT_WHL" >/dev/null
fsrc="$work/f/flint_sglang-0.1.4"
model="$fsrc/flint_sglang/model.py"
check "$model" "$MODEL_SHA"
patch --quiet --no-backup-if-mismatch "$model" < "$HERE/flint_sglang-sglang-0.5.20.patch"
check "$model" "$MODEL_PATCHED_SHA"
mv "$fsrc/flint_sglang-0.1.4.dist-info" "$fsrc/flint_sglang-0.1.4+inf1.dist-info"
retag "$fsrc/flint_sglang-0.1.4+inf1.dist-info/METADATA" "Version: 0.1.4" "Version: 0.1.4+inf1"

# Patched files carry the build's mtime; the zip timestamps come from SOURCE_DATE_EPOCH.
mkdir -p "$OUT"
rm -f "$OUT"/*.whl
"${WHEEL[@]}" pack -d "$OUT" "$src" >/dev/null
"${WHEEL[@]}" pack -d "$OUT" "$fsrc" >/dev/null
cd "$OUT" && sha256sum ./*.whl
