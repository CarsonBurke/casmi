# Sourced by the S1 pack and read scripts. runtime COMMIT: print the directory holding COMMIT's src/, exporting it
# once into data/tmp/inverse2_20261121/runtime/<full sha> with a COMMIT file and a data/ link beside src/ (the
# package resolves data/ there, as bench's sealed runtime does).
runtime() {
  local root=/home/marvin/Documents/repositories/casmi commit rt
  commit=$(git -C "$root" rev-parse --verify "$1^{commit}")
  rt=$root/data/tmp/inverse2_20261121/runtime/$commit
  if [[ ! -f $rt/COMMIT ]]; then
    rm -rf "$rt.tmp" && mkdir -p "$rt.tmp" && git -C "$root" archive "$commit" src | tar -x -C "$rt.tmp"
    ln -s "$root/data" "$rt.tmp/data"
    echo "$commit" > "$rt.tmp/COMMIT" && mv "$rt.tmp" "$rt"
  fi
  echo "$rt"
}
