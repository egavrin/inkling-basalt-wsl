# Implementation checks

## Selected GSQ profile publication (2026-11-27)

This publication tested stock GSQ at 270336 total tokens, automatic experts, a 768 MiB VRAM reserve and 8 CPU workers. The explicit 393216 configuration uses 450 experts, 768 MiB and 10 workers. MX8 and other-context defaults use automatic experts, 512 MiB and 10 workers. `--pool-workers` can override the count. The API model alias is `inkling-2-mini` and the Pi example sets `contextWindow` to 270336.

The [sanitized benchmark aggregate](benchmarks/gsq-270336.json) records independently collected local results using Basalt tree `0026804d2191e2c55ff7cb4d9eddfa122f4ac511`, matching this recipe's historical runtime and retained converter tree, and the reference GSQ pack. No source, dependency or weights pin changed. The benchmark used a local harness and a different local API alias. Publication checks validate the public launcher on the CPU.

The matched input was 265477 cached plus 1973 fresh tokens, giving 267450 total, or 98.93% of 270336. Each selected repeat measured six warm Pi turns after an excluded warmup. Median decode was 228.15 and 229.25 tokens/s. Median full turn time was 5.15597 and 5.11517 s. Minimum sampled Windows available system RAM was 8466 and 8740 MiB. The matched 384K controls measured 67.30 and 67.80 tokens/s, 15.00869 and 14.61557 s, and 4680 and 3994 MiB. These are sampled host RAM minima during request intervals. Continuous minima may be lower between samples. Historical results below and in the README are separate runs.

The selected profile passed a 131092-token marker/tool qualification and a settled 262184-token marker/continuation qualification. The latter reused 262221 cached tokens and handled a requested 32768-token output cap with 8084 tokens left through token fitting. The settled minimum Windows available RAM was 9434 MiB. A rapid-restart attempt returned correct markers and continuation but failed the 8192 MiB memory criterion at 6915 MiB. Memory qualification therefore depends on host state, including restart settling.

Publication validation was CPU-only. WSL dry-run assertions passed for GSQ default (270336/auto/768/8), GSQ 393216 (393216/450/768/10), MX8 default (270336/auto/512/10), GSQ 131072 (131072/auto/512/10), and explicit expert/reserve/worker overrides. Worker counts 17 and 2147483647 passed through unchanged. Counts 0, -1, 2147483648 and non-integer `x` returned argument error status 2. The API alias remained `inkling-2-mini` in all checked commands, and `git diff --check` passed. Use `python3 scripts/serve.py --profile gsq --dry-run` to inspect the selected command, and add `--context 393216` for the retained larger-window defaults. These commands inspect arguments on the CPU. The aggregate contains method, binary/model identity and reviewed measurements. Workload replay requires the private fixtures.

## Historical implementation checks

CPU-only implementation validation on 2026-11-27 passed:

- Parsed every Python script with `ast.parse` and every shell script with `bash -n`.
- Parsed every JSON manifest.
- Generated all four launch contracts (`gsq` and `mx8`, each at 270336 and 131072 context) with `serve.py --dry-run`; checked the declared context, FP8 KV, spec8, suffix0, parallel1, vision off, ten workers, 512/4096 MiB reserves, loopback host, token fitting, read-only model bind, clear environment and network namespace flags.
- Invalid context caps 0 and 1048577 both returned argument error status 2.
- `git diff --check` passed for the tracked working tree at check time.

These checks neither read the full models nor allocate GPU memory. They do not establish that a fresh download, conversion, build, sandbox launch or GPU inference succeeds. Those require the separately recorded acceptance run. No full reconstruction or new runtime result is claimed by this file.

Repeat the cheap syntax and launch inspection from WSL:

```bash
python3 - <<'PY'
import ast, json, pathlib, subprocess
for p in pathlib.Path('scripts').glob('*.py'):
    ast.parse(p.read_text(), filename=str(p))
for p in pathlib.Path('scripts').glob('*.sh'):
    subprocess.run(['bash', '-n', str(p)], check=True)
for p in pathlib.Path('manifests').glob('*.json'):
    json.loads(p.read_text())
print('Syntax and JSON PASS')
PY
python3 scripts/serve.py --profile gsq --dry-run
python3 scripts/serve.py --profile mx8 --context 131072 --dry-run
```

Full runtime smoke is `bash scripts/smoke.sh <context>`. It saves revision, command, inputs, expected and observed results in the local state directory. Never publish local request/response logs without reviewing them.

## WSL2 GPU acceptance on 2026-11-27

Built the pinned source tree with CUDA 13.0.2 and GCC 13.3 on the RTX 5080 reference machine. The new binary SHA256 was `975bfc98aaacdf86aeb479c4ac298bdbb1d4b5541067f67c8db33e9757bff330`. The new virtual environment passed `pip check`.

Assembled both packs using `bash scripts/prepare-packs.sh both` in a separate WSL state directory. The reconstruction reused local copies of the three large pinned input files and verified their SHA256 before conversion. Each derived pack passed the full section, tensor, geometry and tokenizer checks.

| Reconstructed pack | Bytes | SHA256 |
| --- | ---: | --- |
| GSQ IQ3_S + DFlash 2 | 13451914629 | `4bd14a49d986de6624857590e3c16462f7a73d2b4c44ba79d4f0c335bc49cd93` |
| MX8 + DFlash 2 | 19598669487 | `c356ff04a8bd42caa927b197fc90f6a2cb77c3a4fa111d15fd772519e1bab4c5` |

Launched both from a clean GitHub checkout at `3ddaea7ff86743e2807f09533aadd1bd7616f8f5` using the rebuilt Basalt and reconstructed packs, one profile at a time. Both passed the sandbox visibility check, reported loaded at 270336 tokens, returned 391 from the documented smoke request, completed a synthetic tool call and replayed `reasoning_content` on continuation. The larger-context experiment and six-turn Pi measurements are described in the README.

The subsequent dependency update pins Pillow 13.0.0, the patched version reported by GitHub. The updated virtual environment passed `pip check`, a Pillow image API check and Basalt's server help startup.

## Explicit context tuning: focused repair check

CPU-only dry-run checks on 2026-11-27 passed after adding `--expert-cache` and `--vram-reserve-mib`:

- The complete default command remains byte-for-byte equal as an argument list to the original default; automatic expert-cache sizing is preserved by omitting that option.
- Both profiles accept `--context 393216 --expert-cache 450 --vram-reserve-mib 768` and pass exactly those values to Basalt.
- Expert-cache bounds 1 and 3072 pass. The upper bound is the model's 24 physical layers times 128 routed experts; it is an argument bound, not a fit guarantee.
- All three VRAM reserves (512, 768, 1024) pass; default remains 512.
- Cache values -1, 0, 3073 and non-integer `x`; reserve values 0, 513, 2048 and `x`; and context values 0 and 1048577 all return argument error status 2.
- Python syntax parsing passes. No model read, conversion or GPU allocation occurred.

Exact dry-run command:

```bash
python3 scripts/serve.py --profile gsq --context 393216 --expert-cache 450 --vram-reserve-mib 768 --dry-run
```

Observed Basalt command:

```text
/basalt/bin/basalt serve /model/Inkling-2-Mini-GSQ-RCO-IQ3_S-DFlash2.basalt --alias inkling-2-mini --host 127.0.0.1 --port 8191 --parallel 1 --max-context 393216 --kv fp8 --spec 8 --suffix-draft 0 --vision off --pool-workers 10 --vram-reserve-mib 768 --ram-reserve-mib 4096 --fit-max-tokens --request-lines --expert-cache 450
```

This check proves the public launcher can express the independently tested settings. Runtime long-context results belong to the coordinator's separate acceptance evidence.


## Historical Pi-preview default profile

The speed and context measurements above apply to stock GSQ. In a separate
local Pi-preview comparison, the first LoRA generation needed a follow-up repair.
The public recipe preserves the tested 270336 / FP8 / spec 8 / suffix 0 /
automatic experts / 8 workers / 768 MiB VRAM reserve / 4096 MiB RAM reserve /
parallel 1 / no vision / fit-output settings and the pinned Basalt tree.

The local accepted pack was 13,451,914,797 bytes with SHA256
`8e5cd88cc5c7ae75e08f9a690e48fe86f6bdf30d91af265d2feebf06c14385cb`.
Clean reconstruction can have a different whole-file hash because packaging
metadata differs. `pi-pack.py` first applies the stock equivalence checks and
then verifies 96 expected adapted tensor hashes, all 641 untouched tensors
(including 81 DFlash tensors), unchanged metadata and all section checksums.
It records the actual output hash used by the launcher.

Publication acceptance on the WSL2 RTX 5080 reused the previously reconstructed,
verified stock GSQ pack and rebuilt the adapted pack with `bash scripts/prepare-packs.sh`.
The downloader fetched and verified the pinned adapter from Hugging Face. The
result was 13,451,914,629 bytes with SHA256
`c6b9e38a6bcd00fd76fba8acd3683873e544461e0cd08f57cabb51b241fb90a8`.
All 96 merged tensors matched the reference hashes. The verification also
confirmed the 641 unchanged tensors, including all 81 DFlash tensors.

`python3 scripts/serve.py --check-sandbox` passed, and `python3 scripts/serve.py`
loaded the rebuilt default pack at 270336 tokens over its private Unix socket.
After a fresh `bash scripts/install-pi.sh`, the public Pi launcher returned the
official [Three.js OrbitControls documentation](https://threejs.org/docs/pages/OrbitControls.html)
through a live Exa query nested in Code Mode. CPU checks covered Pi startup with
and without search, missing-credential handling and workspace isolation. The
explicit stock GSQ (270336 and 393216) and MX8 launch contracts matched their
previous definitions.

## Step100 default publication (2026-11-30)

The `pi` default now pins Harness Hub step100 revision
`14b5b5ad446a7686eb9cc9f0accfc4e7e4cb0ec2`. The reference manifest contains
96 merged tensor hashes from the accepted local 128-row FP32/Q8_0 merge.
Verification also requires all 641 remaining tensors, including 81 DFlash 2
tensors, to remain unchanged from the verified reconstructed stock pack.
`pi-preview` retains its original input, output and intermediate paths and
full-matrix recipe; legacy verification stamps are disambiguated by filename.

The managed service reports its active model identity over the inference socket
at `/_inkling/service`. Pi requests high reasoning only for step100, with none
for preview, stock and legacy endpoints. Native thinking remains off; payload
replay handling is unchanged. Readiness retries only poll model health; bind or
readiness publication errors exit through cleanup.

On an RTX 5080 in WSL2, `python3 scripts/download.py` downloaded and verified
the pinned adapter. `pi-pack.py build` rebuilt the step100 pack in an isolated
state directory using the previously verified stock GSQ pack and Basalt tree
`0026804d2191e2c55ff7cb4d9eddfa122f4ac511`. All tensor and section checks
passed. The result was 13,451,914,797 bytes, with SHA-256
`4d17bcad612e8318875f122d403bc5b3356733c8a9dd276c0ba84b338caa6f07`,
identical to the accepted local step100 pack.

`serve.py --check-sandbox` passed, and the default `serve.py` loaded the
rebuilt pack with the public alias `inkling-2-mini` and context limit 270336.
`bash scripts/smoke.sh 270336` passed. An offline Pi tool turn read a
previously unseen marker from a workspace file and returned it. Both requests
sent reasoning effort `high`, and the second carried the first response's
`reasoning_content` verbatim alongside the tool result.

Dry-run comparison between revisions found identical arguments for the prior
preview, default GSQ, 393216-token GSQ, MX8 and an explicitly tuned GSQ case.
These runtime checks exercised a short request and tool continuation.

## Step100 runtime comparison (2026-12-01)

The runtime selected on 2026-12-01 was official Basalt `e967a2a5ce36364e30b1c5c2582bab69c15c0840`
plus the four-file GSQ patch in `patches/`; the retained converter remains tree
`0026804d2191e2c55ff7cb4d9eddfa122f4ac511`. Historical measurements above remain
attributed to their original runtime. No pack, adapter or converter change is part
of this promotion.

A local RTX 5080 comparison used AB and BA order, with six exact-input-matched
warm native Pi turns per arm across both orders, 262144 cached tokens, step100 with wire reasoning
high, FP8 KV, 270336 context, spec 8, suffix 0, one slot, eight workers and 768 MiB
VRAM reserve. A was `719337ef6d4f80ae4a6e3ab8a34cd823e478e562` with the same GSQ
patch. B was the selected e967a2a5 runtime. Every oracle and tool/reasoning replay
passed. The benchmark used the local launcher and private request fixtures.

| Metric | A: 719337ef | B: e967a2a5 |
| --- | ---: | ---: |
| Median full warm Pi turn (s) | 9.84465 | 8.89618 |
| Median decode (tokens/s) | 219.9 | 228.3 |
| Cold TTFT (s) | 82.052 | 74.791 |
| Median output tokens | 1938 | 1804 |
| Peak sampled GPU memory (MiB) | 15697 | 15698 |
| Minimum sampled Windows available RAM (MiB) | 7233 | 5613 |

Host state differed between arms; the RAM minima are not a controlled memory
regression estimate. Output lengths also differed, so full-turn time is not a
pure decode-speed comparison. The accepted local B binary SHA256 was
`49e44843a0aa6615208d0bdc068dc6733b8f7cefa236fb9bbd0d63f5b353d908`; the step100
pack SHA256 remained `4d17bcad612e8318875f122d403bc5b3356733c8a9dd276c0ba84b338caa6f07`.
The patch SHA256 is `8bfedba8b6641ab300b5b4ec6cb247430bfaab74868fdad99d436c4c37505602`.

Publication acceptance verified both source trees from an empty state, then ran
`scripts/build.sh` in a prepared upgrade state on WSL2. The build and native GSQ
CPU parity test passed. The converter tree and the verified step100 pack were
reused. The resulting binary launched through the public `scripts/serve.py`
default with a 270336-token window and one slot. The Unix-socket API smoke passed,
and sandboxed Pi sent `reasoning_effort: high` and replayed the model's exact
`reasoning_content` after a real file read. Dry-run comparisons also confirmed
the same backend arguments for the default, preview, GSQ 384K, MX8 and a tuned
profile, with the runtime mount updated in each case.

## Caveling step100 pilot (2026-12-06)

The [sanitized aggregate](benchmarks/caveling-step100-pilot.json) compares prior step100, Caveling attention alone, and Caveling attention composed with step100 on RTX 5080 using the pinned e967 GSQ runtime. Each arm had four valid local Pi tasks and passed 2/4, 3/4, and 3/4 respectively. The long-context subset accounted for two of those four tasks and passed 1/2, 2/2, and 2/2. The aggregate includes metrics and task labels. The fixtures, prompts and raw logs stayed in the local test workspace.

On the two common passing tasks, total wall time was 110.574 s for prior step100 and 89.987 s for the composition (18.6% lower); output tokens were 6736 versus 3822, and estimated reasoning tokens 4361 versus 1751. Common-pass selection must not be interpreted as an unbiased overall speed or quality estimate. Warm decode was 149.07 versus 215.58 tokens/s, and draft acceptance 68.84% versus 81.44%, over 7 and 6 warm requests. Workload/output differences remain confounders. The composed arm reached 261182 prompt tokens, with sampled host free RAM as low as 2107 MiB and peak GPU usage 15808 MiB. These figures do not establish a safe universal memory margin.

The publication checks use a separate reconstruction of the tensors and sections from the same pinned inputs. The pilot used the historical local container. The composition manifest pins source ranges and output tensor digests independently of the builder.

### Default-profile reconstruction (2026-12-06)

The default `bash scripts/prepare-packs.sh` ran in a fresh WSL state with the pinned converter and previously cached inputs. It fetched one uncached native Caveling BF16 range from Hugging Face, verified all 168 input ranges, and assembled the stock GSQ and composed packs from scratch. The verified composition was 13,451,914,629 bytes with SHA256 `f9d5f3ac11cd652fb699611ab9636b11ff728168545221aaf216b08b4b153afb`. All 168 expected output tensor hashes matched. The other 569 tensors, including the 81 DFlash 2 tensors, and all non-GGUF sections matched the reconstructed stock pack.

The public launcher passed `--check-sandbox` and loaded the reconstructed pack on RTX 5080 at a 270336-token context cap. `bash scripts/smoke.sh 270336` returned 391. In a separate sandboxed Pi call with search disabled, the model read a workspace file through a tool and returned the expected marker. Both inference requests carried `reasoning_effort: high`. The follow-up contained the exact `reasoning_content` received before the tool call. CPU dry runs also checked the four explicit fallback profiles.

## Native GSQ runtime promotion (2026-12-06)

The serving runtime now pins official Basalt `828b2434d6fc6b35d5dc87f8ed72f6718f7c34b6`
and unmodified source tree `c0843cc00f42dd7fcde011c6f35d66f1ad6edd11`.
GSQ is native upstream (ancestor `a1915ba4`); the installer does not apply the
historical runtime patch. The converter remains tree
`0026804d2191e2c55ff7cb4d9eddfa122f4ac511`, and model recipes, package contents,
identities and verification stamps are unchanged. Old runtime directories and
historical patch assets remain available for rollback with the prior repository
revision.

The [sanitized local comparison](benchmarks/native-gsq-828b.json) records 6/6
passing cold tasks for each cache-off arm. Median full cold task time was 98.32 s
for the baseline and 91.45 s for the native candidate; the median paired
candidate-minus-baseline difference was -7.97 s. These are full Pi task times,
not a controlled decode throughput claim. Private prompts, task source, responses
and local paths are excluded from the published aggregate.

Disk-cache trials hit the host memory guard at 977 MiB and 370 MiB available
Windows RAM, respectively, and left no snapshot files after shutdown. They do
not establish successful persistent prefix reuse. The public launcher therefore
sets `--conversation-cache-disk-mib 0` explicitly and replaces the old one-slot
CLI spelling with `--max-running 1`. Caveling step100 remains the default, with
270336 context, FP8 KV, spec 8, suffix draft 0, eight CPU workers, 768 MiB VRAM
reserve, 4096 MiB RAM reserve, vision off and high Pi wire reasoning. Existing
context-dependent defaults and explicit profile choices are preserved.

Public installer CPU validation used a fresh private WSL state, the immutable
converter symlink, CUDA toolkit 13.0.2 (compiler 13.0.88), GCC 13, SM120 and two
jobs. `bash scripts/build.sh` completed successfully, including the native
mixed-expert CPU parity check (1/1 passed). The resulting binary SHA256 was
`39df4c0df6f69210531d820c397c49a32e1dff8e43d6ddc7ec9cab8bfa7854c9`.
Twenty profile/context argument checks and the default sandbox dry-run passed.

The foreground launcher now requests shutdown through its private bridge while
keeping the bubblewrap supervisor alive. The service coalesces stop requests to
one backend TERM, permits 30 seconds for cleanup and escalates to kill with exit
124 on timeout; the outer supervisor has a 40-second final bound. Intentional
TERM/Ctrl-C stops return zero, while abnormal backend exit codes are preserved.

Both the managed WSL launcher and the public launcher ran with their default
profile on the Windows/WSL2 RTX 5080 host (16 GiB VRAM, 32 GiB system RAM).
The public test reused the previously verified Caveling package. Each run used
the private Unix socket, retrieved a marker from the beginning of a long Pi
session, then read a file using a tool. Pi sent `reasoning_effort: high` on both
requests and replayed the exact nonempty `reasoning_content` after the tool call.

| Launch | First prompt tokens | Follow-up prompt tokens | Minimum available Windows RAM |
| --- | ---: | ---: | ---: |
| Managed WSL launcher | 262450 | 262535 | 2921 MiB |
| Public installer and launcher | 262390 | 262464 | 3184 MiB |

Both servers logged an orderly shutdown. The public launcher exited with status
0 and removed its socket and readiness file.
