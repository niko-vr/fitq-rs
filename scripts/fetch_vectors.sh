#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
#
# Fetch the upstream FITQ 2.0 format specification (FORMAT.md) and the official
# conformance vectors (vectors_v2/) from Morrowmake/fitq at a pinned commit.
#
# Usage: scripts/fetch_vectors.sh [vectors-dest-dir]
#
#   FORMAT.md     -> ./FORMAT.md
#   vectors_v2/   -> ./vectors_v2 (or $1)
#
# Both are Apache-2.0 and stay untracked in this repository; every file is
# verified against the SHA-256 of the pinned commit. `cargo test` also
# downloads the vectors on demand into target/fitq-vectors/ when vectors_v2/
# is absent.

set -eu

COMMIT=ee2a20dc321319ad942fbe9fa86219058e3b3c4d
ROOT="https://raw.githubusercontent.com/Morrowmake/fitq/$COMMIT"
BASE="$ROOT/vectors_v2"
DEST="${1:-vectors_v2}"

check() {
    out="$1"
    sha="$2"
    [ -f "$out" ] && [ "$(sha256sum "$out" | cut -d' ' -f1)" = "$sha" ]
}

fetch() {
    rel="$1"
    sha="$2"
    out="$DEST/$rel"
    mkdir -p "$(dirname "$out")"
    if check "$out" "$sha"; then
        echo "ok      $rel"
        return 0
    fi
    curl -fsSL --retry 2 -o "$out.part" "$BASE/$rel"
    got="$(sha256sum "$out.part" | cut -d' ' -f1)"
    if [ "$got" != "$sha" ]; then
        rm -f "$out.part"
        echo "FAILED  $rel: sha256 $got != $sha" >&2
        exit 1
    fi
    mv "$out.part" "$out"
    echo "fetched $rel"
}

fetch EXPECTED.json ecf55c972d4269e22948536e84e1d013ff4e75da38742658ec056c7fe836e8ff
fetch README.md 3bce79233d0f83be6db2c80e5c864a156b26580b382003e28b20e8d817433fe6
fetch e2e_256x512/e2e_expected.json c2a3c4c670006881e761cfcb9f8e9485634fede25ec73423c5c84a63f48de072
fetch e2e_256x512/e2e_reference.npz 201878667f99cc86a1ceaabb86dafada717afbde06aabb3b1a29f4928ea5ee5a
fetch e2e_256x512/fitq_manifest.json c98be1eae91e28c2fc971c532db83a9fe1ab06939eab50a11ab5a7f92ebc7440
fetch e2e_256x512/model.safetensors d83c162b6b44f898850ec806dab3a68aa011bed8c05b77a38b4e37843db0bb4a
fetch e2e_256x512/model.safetensors.index.json e3caa0ef4a6990d9cc5f2a989125778cb1a0ca81c1c9c8fdabbc103f29d60566
fetch sharded/config.json 6c5b7e9ee1412dbb36a36dd56e65ec89c3a43715b0e8eebcac31a5dcb329cd90
fetch sharded/fitq_manifest.json 57052e4b9fc05140c37bd742cf35baf30c4f307d41908795ee93b5485ca413bf
fetch sharded/model-00001-of-00004.safetensors 42fb5d9d69fd1cfb5a0c501e2565c4e34abcd0ecfc0e8a3db485ec5c72371c3b
fetch sharded/model-00002-of-00004.safetensors e7ae6d0bcc778deafa9f136d0148249a8fe67074d9aca53f4d1716d1881d3673
fetch sharded/model-00003-of-00004.safetensors 08f0f8b5e81647cdfc0a55870a2c63f979cb166b046169605cf4ab040ccf26b0
fetch sharded/model-00004-of-00004.safetensors ede78075ddc2f780ea18b28e1d212f2650b514c8a261f89a22cec66dace89f1b
fetch sharded/model.safetensors.index.json 6e1dd9e735bd4f8f689b1a9180877287ee675d9f96e051513d173762f3b2d8cf
fetch sharded/tokenizer.json e0e77b70ca77d0be8f321590c0deb449d364cc3c4edaeaa6eef40636d56a298e
fetch single/fitq_manifest.json 9b10a2d00aa3f5deece39f1da5fe48d4c16c8a503d8ab6530e5da392d94cd75a
fetch single/model.safetensors c79e642af740dca0a51a372e512165d7c5ebb282f5460c90c98225df394fff16
fetch single/model.safetensors.index.json 8e13696109b2239398b8679a4ba89ae201f537df1f4d34148033346aa86d740c

SPEC_SHA=bc335cecf350340d5dfaeadfafd0f5858068ee8ffb35de11c444bc8d78264aad
if check FORMAT.md "$SPEC_SHA"; then
    echo "ok      FORMAT.md"
else
    curl -fsSL --retry 2 -o FORMAT.md.part "$ROOT/FORMAT.md"
    got="$(sha256sum FORMAT.md.part | cut -d' ' -f1)"
    if [ "$got" != "$SPEC_SHA" ]; then
        rm -f FORMAT.md.part
        echo "FAILED  FORMAT.md: sha256 $got != $SPEC_SHA" >&2
        exit 1
    fi
    mv FORMAT.md.part FORMAT.md
    echo "fetched FORMAT.md"
fi

echo "FORMAT.md and vectors_v2 ready in $DEST (Morrowmake/fitq $COMMIT, Apache-2.0)"
