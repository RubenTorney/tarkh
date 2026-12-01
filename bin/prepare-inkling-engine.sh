#!/usr/bin/env bash
# Reconstruct the source tree used to build RTorney's Inkling-2-Mini GGUFs.
set -euo pipefail

destination=$1
pins=$2
base=652d559edf278347160baeb91ab654ac57ac429e
tree=7b7da9f352070b988133f70d9be5d89518839ea5
tag=b12572-mix-8eebad4
upstream=https://github.com/unslothai/llama.cpp.git

staging=$(mktemp -d "$(dirname "$destination")/inkling-source.XXXXXXXX")
trap 'rm -rf -- "$staging"' EXIT
repo="$staging/git"
merge_tool="$staging/additive_merge.py"
git clone --quiet --no-checkout --filter=blob:none "$upstream" "$repo"
refs=()
while read -r origin number commit; do
  refs+=("refs/pins/$commit:refs/pins/$commit")
done < "$pins"
git -C "$repo" fetch --quiet --no-tags origin "$base" "refs/tags/$tag:refs/tags/$tag" "${refs[@]}"
git -C "$repo" show "$tag:scripts/unsloth/additive_merge.py" > "$merge_tool"
git -C "$repo" checkout --quiet --detach "$base"

while read -r origin number commit; do
  if git -C "$repo" -c user.name=Tarkh -c user.email=tarkh@localhost \
      -c merge.conflictStyle=diff3 merge --quiet --no-ff \
      -m "Merge $origin#$number @ $commit" "$commit" </dev/null; then
    continue
  fi
  (cd "$repo" && python3 -I "$merge_tool" </dev/null)
  if [[ -n "$(git -C "$repo" diff --name-only --diff-filter=U)" ]]; then
    printf 'Unresolved Inkling source merge: %s#%s\n' "$origin" "$number" >&2
    exit 1
  fi
  git -C "$repo" -c user.name=Tarkh -c user.email=tarkh@localhost \
    commit --quiet --no-edit
done < "$pins"

actual=$(git -C "$repo" rev-parse 'HEAD^{tree}')
if [[ "$actual" != "$tree" ]]; then
  printf 'Unexpected Inkling source tree: %s (expected %s)\n' "$actual" "$tree" >&2
  exit 1
fi

mkdir "$staging/archive"
git -C "$repo" archive HEAD | tar -x -C "$staging/archive"
touch "$staging/archive/.quanta-$tree"
if [[ -e "$destination" ]]; then
  mv -- "$destination" "$staging/previous"
fi
mv -- "$staging/archive" "$destination"
