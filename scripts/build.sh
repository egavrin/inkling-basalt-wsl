#!/usr/bin/env bash
source "$(dirname -- "$0")/common.sh"
src="$STATE/basalt"
if [[ ! -e $src ]]; then
    git clone --no-checkout https://github.com/jesdga95/basalt.git "$src"
    git -C "$src" fetch https://github.com/ahostbr/basalt.git acaa96a6cb6a35b79f7e264bf2a480496814d2b9
    git -C "$src" checkout --detach 0f578db2e5f5601980f00dde09e0ba9e13c43718
    git -C "$src" -c user.name=Reproducible-build -c user.email=build@localhost cherry-pick \
        2ca45f57312922936e4f6f22e341636e8cfac407 19e0410ff6e40555546fdfa52c601ddb11870ba7 \
        7a66425cff98d64324c14eebc4744a5a75487145 acaa96a6cb6a35b79f7e264bf2a480496814d2b9
fi
[[ $(git -C "$src" rev-parse 'HEAD^{tree}') == 0026804d2191e2c55ff7cb4d9eddfa122f4ac511 ]]
[[ -z $(git -C "$src" status --porcelain --untracked-files=no) ]]
# Preserve the legacy converter checkout and all existing pack metadata.
mapfile -t pins < <(python3 - "$REPO/manifests/runtime.json" <<'PY'
import json, sys
p = json.load(open(sys.argv[1]))
for key in ('upstream_revision', 'patched_tree', 'patch_sha256', 'source_directory'):
    print(p[key])
PY
)
revision=${pins[0]}
patched_tree=${pins[1]}
patch_sha=${pins[2]}
runtime="$STATE/${pins[3]}"
patch="$REPO/patches/gsq-inkling2.patch"
printf '%s  %s\n' "$patch_sha" "$patch" | sha256sum --check --status
verify_runtime() {
    local checkout=$1
    if [[ $(git -C "$checkout" rev-parse HEAD) != "$revision" ]] ||
       [[ $(git -C "$checkout" write-tree) != "$patched_tree" ]] ||
       ! git -C "$checkout" diff --quiet; then
        printf 'Runtime source verification failed: %s\nExpected upstream %s and patched tree %s. Preserve and inspect this directory; move it aside explicitly before retrying a fresh build.\n' "$checkout" "$revision" "$patched_tree" >&2
        return 1
    fi
}
if [[ ! -e $runtime ]]; then
    mkdir -p "$(dirname -- "$runtime")"
    staging=$(mktemp -d "${runtime}.partial.XXXXXX")
    # An interrupted checkout never occupies the final runtime path. Retain it
    # for inspection; a retry uses a fresh staging directory.
    printf 'Preparing runtime in %s (safe to inspect after interruption)\n' "$staging"
    git clone --no-checkout https://github.com/jesdga95/basalt.git "$staging"
    git -C "$staging" fetch origin "$revision"
    git -C "$staging" checkout --detach "$revision"
    git -C "$staging" apply --index "$patch"
    verify_runtime "$staging"
    # -T prevents nesting into a concurrently created destination.
    mv -T -- "$staging" "$runtime"
fi
verify_runtime "$runtime"
"$CUDA_HOME/bin/nvcc" --version | grep -q 'release 13.0'
[[ $(g++-13 -dumpversion) == 13 ]]
export PATH="$CUDA_HOME/bin:$PATH"
cmake -S "$runtime" -B "$STATE/build-e967a2a5-gsq" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DBASALT_MODELS=inkling2 -DCMAKE_C_COMPILER=gcc-13 -DCMAKE_CXX_COMPILER=g++-13 \
    -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" -DCUDAToolkit_ROOT="$CUDA_HOME" \
    -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-13 -DCMAKE_CUDA_ARCHITECTURES=120 \
    -DBUILD_TESTING=ON -DPython3_EXECUTABLE=/usr/bin/python3
cmake --build "$STATE/build-e967a2a5-gsq" --target basalt inkling2_native_expert_cpu_parity -j "${BUILD_JOBS:-2}"
ctest --test-dir "$STATE/build-e967a2a5-gsq" -R '^inkling2_native_expert_cpu_parity$' --output-on-failure
python3 - "$REPO" "$STATE" "$runtime" <<'PY'
import hashlib, json, pathlib, sys
repo, state, runtime = map(pathlib.Path, sys.argv[1:])
record = json.loads((repo / 'manifests/runtime.json').read_text())
record['binary_sha256'] = hashlib.sha256((runtime / 'bin/basalt').read_bytes()).hexdigest()
tmp = state / 'runtime-build.json.partial'
tmp.write_text(json.dumps(record, indent=2) + '\n')
tmp.replace(state / 'runtime-build.json')
PY
python3 -m venv "$STATE/venv"
"$STATE/venv/bin/pip" install -r "$REPO/requirements.txt"
