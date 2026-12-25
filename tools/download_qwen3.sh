#!/usr/bin/env bash
# Downloads Qwen3-0.6B as it is published, 1.5 GB, into the directory given.
#
#   bash tools/download_qwen3.sh models/qwen3-0.6b
#
# One revision, and the hash of every file: a published model can be replaced under its
# name, and what examples/qwen3_check.cpp says is about this one. A file that is already
# there and matches is left alone; a partial download is resumed.
#
# The weights are Alibaba Cloud's, under Apache 2.0; the licence comes with them.
set -euo pipefail

DIR="${1:?usage: download_qwen3.sh <directory>}"
REVISION=c1899de289a04d12100db370d81485cdf75e47ca
BASE="${QWEN3_URL:-https://huggingface.co/Qwen/Qwen3-0.6B/resolve/$REVISION}"

hash_of() {
    if command -v sha256sum > /dev/null; then sha256sum "$1"; else shasum -a 256 "$1"; fi |
        sed 's/^\\//' | cut -d' ' -f1
}

mkdir -p "$DIR"
while read -r want file; do
    if [ -f "$DIR/$file" ] && [ "$(hash_of "$DIR/$file")" = "$want" ]; then
        echo "  already there: $file"
        continue
    fi
    echo "  downloading $file..."
    curl -sSL --fail --retry 3 -C - -o "$DIR/$file.part" "$BASE/$file"
    if [ "$(hash_of "$DIR/$file.part")" != "$want" ]; then
        rm -f "$DIR/$file.part"
        echo "$file is not the file this expects; nothing was kept." >&2
        exit 1
    fi
    mv -f "$DIR/$file.part" "$DIR/$file"
done <<'FILES'
832dd9e00a68dd83b3c3fb9f5588dad7dcf337a0db50f7d9483f310cd292e92e LICENSE
660db3b73d788119c04535e48cf9be5f55bc3100841a718637ae695b442f27dd config.json
2325da0f15bb848e018c5ae071b7943332e9f871d6b60e2ed22ca97d4cb993d2 generation_config.json
d5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101 tokenizer_config.json
aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4 tokenizer.json
f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b model.safetensors
FILES

echo
echo "Qwen3-0.6B is in $DIR"
