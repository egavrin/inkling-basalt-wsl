# Qwen4 GSQ-RCO on Basalt 0.7.2

The [Qwen preset](../manifests/qwen4-gsq-rco-256k-dflash2-072.json) records the validated WSL2 profile for RTX 5080 16 GiB and 32 GiB host RAM. It uses Qwen4-35B-A3B GSQ-RCO IQ3_XXS, DFlash 2 at spec 8, INT8 KV, one request slot, a 270,336-token window, and reasoning high. The qualification used the release binary and no LoRA.

## Pinned inputs

- [Basalt 0.7.2 Linux x64 release](https://github.com/jesdga95/basalt/releases/tag/v0.7.2) at [c696074](https://github.com/jesdga95/basalt/commit/c696074aa19b348df8efcdf2ce5da31f3a61293e). The archive SHA-256 is `2fea0afddfc95f6860628905c8001d6bb1e65e4514ff6e923c8cc241346aa04d`. The binary SHA-256 is in the preset.
- [Base GSQ-RCO Basalt package at e7ca237](https://huggingface.co/DjsantiX/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-Basalt/tree/e7ca237bedd03dad46538889552f307d77f092de) and [RadixArk DFlash 2 at 162f0a5](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/tree/162f0a55c9d0649a91eaf7d4514df15f6c5c95c8). Use the pinned Basalt converter to add the drafter to a disposable copy of the base package.

```bash
python "$basalt_source/tools/convert/convert.py" \
  --drafter "$drafter_dir" --into "$combined_pack" --undo-dir "$undo_dir"
```

Verify the combined package against the [pack manifest](../manifests/qwen4-dflash2-pack-verification.json) before serving it. All 16 recorded non-metadata sections, including the original MTP weights, have the same digests as the original package. The measured package was stored on native ext4 in WSL2. The preset's paths describe the measured host. Use your own paths for `basalt_bin` and `combined_pack`.

```bash
"$basalt_bin" serve --host 127.0.0.1 --port 8191 --model "$combined_pack" \
  --alias qwen4-35b-a3b --gpu 0 --max-context 270336 --max-running 1 \
  --kv int8 --ple-io direct --drafter dflash2 --spec 8 --reasoning-effort high \
  --vram-reserve-mib 768 --resident-budget-gib 6 --stall-seconds 180 \
  --fit-max-tokens --expert-cache auto --checkpoint-pool-mib 256
```

The serve command captures the engine arguments. The measured WSL launcher also ran in a sandbox with its own verified systemd scope mounted read-only at `/sys/fs/cgroup`. It used a cold `MemoryHigh=12G`, `MemoryMax=14G`, and `MemorySwapMax=0`, then lifted `MemoryHigh` at warm transition while retaining the hard limit. The host monitor stopped the run below 3,072 MiB available Windows RAM. An experiment with the scope hidden from Basalt was unstable. This repository holds the preset and measurements. The existing Inkling installer serves its separately documented profiles.

## Paired run on RTX 5080

Both runtimes served the same combined package, engine flags, and memory limits. Each arm completed two cold prompts of 262,473 input tokens and twelve warm requests with 262,468 cached tokens and 768 output tokens. Timings below are medians, except for the memory peaks and minimum.

| Metric | Basalt 0.7.1 | Basalt 0.7.2 |
| --- | ---: | ---: |
| Cold prefill | 34.9 s | 28.3 s |
| Cold time to first token | 35.50 s | 28.86 s |
| Warm engine decode | 359.30 tok/s | 382.75 tok/s |
| Warm time to first token | 0.284 s | 0.218 s |
| Peak device VRAM | 15,837 MiB | 15,126 MiB |
| Peak cgroup RAM | 12,379 MiB | 12,342 MiB |
| Minimum available Windows RAM | 7,077 MiB | 7,633 MiB |
| Pi with Exa, passing trials | 3/4 | 3/4 |
| Pi with Exa, median time across all trials | 41.45 s | 36.70 s |

The Pi sample used two tasks, two seeds, and `reasoning high`. Every trial successfully called Exa once and replayed reasoning. One patch per runtime failed its tests. The 382.75 tok/s result measures warm engine decode on the repeated payload. Pi latency includes the full tool-using turn.
