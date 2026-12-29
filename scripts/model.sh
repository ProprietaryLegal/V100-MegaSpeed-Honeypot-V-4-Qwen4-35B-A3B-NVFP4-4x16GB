#!/usr/bin/env bash
# Gets the model and the drafter at pinned revisions, checks every file, and packs both for four cards into $PACK_DIR.
# The pack fits one layout, see LAYOUT in RUNNING.md. For the other one run this again with LAYOUT set; a model that is still there is not fetched again.
# Goes on where it stopped. The server reads the pack only: afterwards $MODEL_DIR and $DRAFTER_DIR may be deleted.
source "$(dirname "$0")/env.sh"
set_layout
[[ -x "$ONECAT" ]] || { echo 'Run scripts/build.sh first.' >&2; exit 1; }
[[ ! -e "$PACK_DIR/pack_meta.json" ]] || { echo "The pack for LAYOUT=$LAYOUT is complete in $PACK_DIR."; exit 0; }

get() {  # get REPOSITORY REVISION FOLDER LIST GIGABYTES
    local repo=$1 revision=$2 folder=$3 list=$4 gb=$5 file need free
    mkdir -p "$folder"
    need=$(( gb - $(du -s --block-size=1000000000 "$folder" | cut -f1) )) free=$(df -P --block-size=1000000000 "$folder" | awk 'NR == 2 {print $4}')
    (( free >= need )) || { echo "$folder needs $need GB more and has $free." >&2; exit 1; }
    while read -r _ file; do
        [[ -e "$folder/$file" ]] && continue
        echo "$file"
        mkdir -p "$(dirname "$folder/$file")"
        curl -fL -C - --retry 5 -o "$folder/$file.part" "https://huggingface.co/$repo/resolve/$revision/$file"
        mv "$folder/$file.part" "$folder/$file"
    done < "$list"
    echo "Checking $repo."
    (cd "$folder" && sha256sum --quiet -c "$ROOT/$list") ||
        { echo "A file in $folder is not the published one (named above). Delete that file and run scripts/model.sh again." >&2; exit 1; }
}
get RadixArk/Qwen4-35B-A3B-NVFP4 b5e5f103d0413640b83981af5b9cb932fd0e6d53 "$MODEL_DIR" config/model.sha256 48
get incoai/Qwen4-35B-A3B-DFlash2 c57d1bbcaafd9d1f76926faeec721d46328d4272 "$DRAFTER_DIR" config/drafter.sha256 1

parent=$(dirname "$PACK_DIR")
mkdir -p "$parent"
free=$(df -P --block-size=1000000000 "$parent" | awk 'NR == 2 {print $4}')
(( free >= 47 )) || { echo "$PACK_DIR needs 47 GB and has $free. Set PACK_DIR to a folder on another disk." >&2; exit 1; }
new=$(mktemp -d "$PACK_DIR.XXXXXX")
trap 'rm -rf "$new"' EXIT
echo "Packing for four cards, LAYOUT=$LAYOUT, some minutes."
# --shard-embed: one word table over the four cards instead of one on each.
shape=(--tp 4 --shard-embed)
[[ "$LAYOUT" == tensor ]] || shape=(--tp 1 --pp 4)
CUDA_VISIBLE_DEVICES='' ONECAT_BACKEND_LIB_DIR="$BUILD_DIR/cpp" LD_LIBRARY_PATH="$BUILD_DIR/lib:$CUDA_HOME/lib64" \
    "$ONECAT" pack --model "$MODEL_DIR" --dflash2-dir "$DRAFTER_DIR" --out "$new" "${shape[@]}"
[[ ! -d "$PACK_DIR" ]] || rmdir "$PACK_DIR"
chmod 755 "$new"
mv "$new" "$PACK_DIR"
trap - EXIT
echo "The pack for LAYOUT=$LAYOUT is complete in $PACK_DIR."
