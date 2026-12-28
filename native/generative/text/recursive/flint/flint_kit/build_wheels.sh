#!/usr/bin/env bash
# Build the two patched wheels in whl/ that requirements.txt installs, so the app's install step
# does what the Flint kit's install.sh did in setup() (INF-1522: under the engine's install_mode
# enforce the venv is read-only once installed, and setup() can no longer pip install or patch it).
#
#   bash build_wheels.sh            # writes whl/*.whl and prints their sha256
#
# Inputs, each checked against its sha256 before use:
# - sglang 1.0.1, cp312 x86_64, from PyPI;
# - the kit's fa4-learned-sink-fix.patch and flint_sglang-0.1.4 wheel from RecursiveSI/flint at
#   REVISION (inference.py), the files the kit's install.sh read.
#
# Outputs:
# - sglang-1.0.1+flint1: the kit's FA4 learned-sink fix applied to SGLang's vendored FA4 SM100
#   kernel (kernels/ops/attention/flash_attn/cute/ since 0.5.20). 1.0.1 still lacks the fix; the
#   kit's patch applies with line offsets only. SGLang's own pins stay: the kit's FlashInfer
#   0.6.16.post1 and CUTLASS DSL 4.6.2 are older than 1.0.1's 0.7.7 and 4.8.0.
# - flint_sglang-0.1.4+inf2: the kit's wheel with flint_sglang-sglang-1.0.1.patch. SGLang ships
#   Flint's config, model and "flint" parsers from 1.0.0. model.py becomes a subclass of SGLang's
#   FlintForCausalLM that keeps the kit's startup checks; plugin.py stops registering the kit's
#   FlintConfig and replaces SGLang's "flint" tool-call and reasoning parsers with the kit's (the
#   kit's plugin refused to register over an existing name, which would stop SGLang 1.0 at load).
#
# Re-run after moving sglang, REVISION or a patch, then update requirements.txt's paths and
# requirements.txt.compiled / requirements.lock. SOURCE_DATE_EPOCH makes the zips reproducible:
# the same inputs give the same sha256.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="$HERE/whl"
REVISION=2a247be0c0aec895ccb0ac7ca92229ec6df37288
KIT="https://huggingface.co/RecursiveSI/flint/resolve/$REVISION/sglang"

SGLANG_WHL=sglang-1.0.1-cp312-cp312-manylinux_2_34_x86_64.whl
SGLANG_SHA=5afc54852b2842395dbac8ab3ac5fb8f87442a1ce0d2dac2accb1009c8d6ab15
FA4_PATCH_SHA=b8e3a13333f8ac1a2048ab530741494a2727ba6c60bf25a05a40fe02f868c00b
FLINT_WHL=flint_sglang-0.1.4-py3-none-any.whl
FLINT_SHA=f9d1ba4ec8ddfb1d09d386e7995f56732431066587a73e0fb458d80de6e605cb

# SGLang 1.0.1's FA4 kernel before and after the kit's patch.
KERNEL_SHA=d921595882599398ff3d58280d2f19e1f41ecdcc06c71e64501d19debe4dafd3
KERNEL_PATCHED_SHA=d2fc926b162eceeec91ff96c3540f7eb78159f54c4f25420a1356bb355ed6529
# flint_sglang's model.py and plugin.py before and after flint_sglang-sglang-1.0.1.patch.
MODEL_SHA=948d721be04e0af086021a1d26bd9a7620d2313bf09442739bebbebcf6cb9bf3
MODEL_PATCHED_SHA=a43e81bc86f17add96ce949d63403717b0c0137a3c936a19e9631beac65c3252
PLUGIN_SHA=f48ae691e77ef006c6cd1e9b9f6446abbbea3a7e29f4a327337b9cb9b6aaf97c
PLUGIN_PATCHED_SHA=72a63898ba2c4a1e3524beaa7a7221fd49c8d7e185ec3f2398720e1696b76701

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
fetch "$(pypi_url sglang 1.0.1 "$SGLANG_WHL")" "$SGLANG_WHL" "$SGLANG_SHA"
fetch "$KIT/fa4-learned-sink-fix.patch" fa4.patch "$FA4_PATCH_SHA"
fetch "$KIT/$FLINT_WHL" "$FLINT_WHL" "$FLINT_SHA"

# sglang: patch the FA4 kernel, move the version, repack.
"${WHEEL[@]}" unpack -d "$work/u" "$work/$SGLANG_WHL" >/dev/null
src="$work/u/sglang-1.0.1"
kernel="$src/sglang/kernels/ops/attention/flash_attn/cute/flash_fwd_sm100.py"
check "$kernel" "$KERNEL_SHA"
patch --quiet --no-backup-if-mismatch "$kernel" < "$work/fa4.patch"
check "$kernel" "$KERNEL_PATCHED_SHA"
mv "$src/sglang-1.0.1.dist-info" "$src/sglang-1.0.1+flint1.dist-info"
retag "$src/sglang-1.0.1+flint1.dist-info/METADATA" "Version: 1.0.1" "Version: 1.0.1+flint1"

# flint_sglang: model.py and plugin.py for SGLang 1.0.1, repack.
"${WHEEL[@]}" unpack -d "$work/f" "$work/$FLINT_WHL" >/dev/null
fsrc="$work/f/flint_sglang-0.1.4"
check "$fsrc/flint_sglang/model.py" "$MODEL_SHA"
check "$fsrc/flint_sglang/plugin.py" "$PLUGIN_SHA"
patch --quiet --no-backup-if-mismatch -p1 -d "$fsrc" < "$HERE/flint_sglang-sglang-1.0.1.patch"
check "$fsrc/flint_sglang/model.py" "$MODEL_PATCHED_SHA"
check "$fsrc/flint_sglang/plugin.py" "$PLUGIN_PATCHED_SHA"
mv "$fsrc/flint_sglang-0.1.4.dist-info" "$fsrc/flint_sglang-0.1.4+inf2.dist-info"
retag "$fsrc/flint_sglang-0.1.4+inf2.dist-info/METADATA" "Version: 0.1.4" "Version: 0.1.4+inf2"

# Patched files carry the build's mtime; the zip timestamps come from SOURCE_DATE_EPOCH.
mkdir -p "$OUT"
rm -f "$OUT"/*.whl
"${WHEEL[@]}" pack -d "$OUT" "$src" >/dev/null
"${WHEEL[@]}" pack -d "$OUT" "$fsrc" >/dev/null
cd "$OUT" && sha256sum ./*.whl
