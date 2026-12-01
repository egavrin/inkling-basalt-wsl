# GSQ runtime patch

`gsq-inkling2.patch` is the exact four-file GSQ compatibility patch validated on
Basalt `e967a2a5ce36364e30b1c5c2582bab69c15c0840`. It retains the mixed expert
stride/load checks and native CPU parity test from Ryan Delin (ahostbr),
[commit acaa96a6](https://github.com/ahostbr/basalt/commit/acaa96a6cb6a35b79f7e264bf2a480496814d2b9),
rebased onto the newer upstream source. Basalt is by Jesús Gulfo, under the
[MIT license](BASALT-LICENSE.txt). Preserve this attribution and license.

The patch SHA256 and final Git tree are pinned in `../manifests/runtime.json`.
It changes CMakeLists.txt, the Inkling CPU experts and model loader, and adds
`tests/models/inkling2/native_expert_cpu_parity.cpp`. It does not change converters,
model bytes, adapter weights, or the one-slot serving configuration.
