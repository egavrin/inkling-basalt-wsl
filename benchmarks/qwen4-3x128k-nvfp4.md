# Qwen4 with three 128K agents and NVFP4 KV

The [opt-in preset](../manifests/qwen4-gsq-rco-128k-3slot-nvfp4-dflash2-072.json) serves the same GSQ-RCO IQ3_XXS + DFlash 2 pack as the [single-slot Qwen preset](qwen4-basalt-072.md). It uses an NVIDIA RTX 5080 under WSL2 with three slots and 147,456 positions per slot. The tested requests each occupied about 128K positions, leaving room for generation and tool results.

This preset pins Basalt [8487f553](https://github.com/jesdga95/basalt/commit/8487f553530ff20b56e8e391a783a671dc7e405c), a post-release source build that reports version 0.7.2. The archive from the 0.7.2 release uses a different commit. The preset records the exact Linux x86-64 binary and model package SHA-256 values from the measured setup.

## Build and serve

Run the following in Ubuntu WSL2 with CUDA 13, CMake, Ninja, and the upstream Basalt build prerequisites. Reproduce the pinned inputs and combined model package using the [single-slot pack recipe](qwen4-basalt-072.md).

```bash
git clone https://github.com/jesdga95/basalt.git basalt-three-agent
git -C basalt-three-agent checkout --detach 8487f553530ff20b56e8e391a783a671dc7e405c
cmake -S basalt-three-agent -B basalt-three-agent/build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DBASALT_MODELS=qwen4exp \
  -DCMAKE_CUDA_ARCHITECTURES=120-real -DBUILD_TESTING=OFF
cmake --build basalt-three-agent/build --target basalt --parallel 4
```

Run the built executable with the source tree's runtime support files available. Set `basalt_bin` to the binary, `combined_pack` to the prepared package, and `qwen_cache_dir` to a private writable ext4 directory dedicated to this NVFP4 profile. The measured WSL sandbox mapped those inputs into its namespace. Its cgroup used a 12 GiB MemoryHigh, 14 GiB MemoryMax and zero swap. A Windows host monitor stopped the run below 3,072 MiB available RAM.

```bash
install -d -m 0700 "$qwen_cache_dir"
"$basalt_bin" serve --host 127.0.0.1 --port 8191 --model "$combined_pack" \
  --alias qwen4-35b-a3b --gpu 0 --max-context 147456 --max-running 3 \
  --kv nvfp4 --ple-io direct --drafter dflash2 --spec 8 --reasoning-effort high \
  --vram-reserve-mib 768 --resident-budget-gib 6 --stall-seconds 180 \
  --fit-max-tokens --expert-cache auto --checkpoint-pool-mib 256 \
  --conversation-cache-disk-mib 8192 --conversation-cache-disk-queue-mib 4096 \
  --conversation-cache-dir "$qwen_cache_dir"
```

Use separate Pi workspaces for independent histories. Allow active requests to finish before a graceful shutdown so Basalt can finish writing eligible snapshots.

## RTX 5080 qualification

The same three Pi coding tasks began with 131,085, 131,105, and 131,098 input tokens. Exa was available on demand. Two slots with INT8 KV completed all three passing patches in 90.63 seconds. Three slots with NVFP4 KV completed all three passing patches in 82.12 seconds. Basalt logged all three slots decoding concurrently, a 3.1 GiB planned KV ceiling, and at least 5,025 MiB available Windows RAM across the full arm. These timings describe one wave per setting, with different generated token counts.

For a separate synthetic restart check, three requests of 131,110 tokens each recovered 131,105 tokens per request from disk. All three streams completed in 5.83 seconds. This check used a matched long prefix for each request.
