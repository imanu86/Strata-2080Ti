# Recurrent Flash Next on the Daily expert peers

This experimental CUDA port starts at Daily revision `9a610f59` and uses the recurrent core adapter from the [Alesha Strata fork](https://github.com/alesha-pro/Strata/tree/feat/looped-qwen4exp). Build the usual `strata` CUDA target and add the following arguments to a single-request Daily `--serve` launch:

```text
--loop-adapter PATH/ckpt_final.safetensors --loop-passes 2
```

Use the adapter's accompanying metadata and a compatible 512-expert Flash Next base. The tested adapter revisits physical layers 16 through 31 and uses distinct recurrent and attention states on each pass. Its 64 visits share the original 48 layers' weights. The reasoning prompt and output-token limit are client settings. An adapter makes no promise about the length of an individual answer. [Adapter and evaluation](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next)

The Daily peer configuration remains available with `--peer-device 1,2` and explicit `--peer-slots`. With an adapter, the fork uses conventional per-layer expert dispatch. The fused persistent peer kernel and staged EP prefill assume monotonic layer visits and are disabled for recurrent requests. MTP uses the recurrent verifier. The initial port supports a single active request in serve mode. Persistent identities include the adapter and its loop settings. To run the ordinary Daily path, omit the loop arguments.

## Validation on Windows

CUDA 12.6, SM75/86, IQ3_XXS, RTX 3080 Ti primary, modified 22 GB RTX 2080 Ti and RTX 3060 expert peers. The T2 run placed 2,075, 12,000 and 3,300 experts on the respective devices. The paired SQL prompt was 155 tokens, with thinking enabled, temperature zero, a 4,096-token output cap, MTP spec 4, maximum context 262,144 and 32,768 resident KV positions. This exercises a short prompt; long-context and concurrent serving are unvalidated.

The fork's T2 decode reached 49.0 tokens/s and produced a final query after 1,721 tokens. The query passed 1/5 fixed fixtures and 9/200 additional event sequences: it could pair a start event with an earlier stop. This build is experimental. In a separate single-GPU T2 comparison, the upstream-derived and fork binaries generated the same first 32 greedy tokens on the same input without MTP. First-window logits selected the same token; their KL divergence was 0.00131 nats. This checks initial agreement only.

On the same prompt, the rebuilt branch without the adapter reached the 4,096-token cap at 81.7 tokens/s without returning SQL. Two runs of the installed Daily produced correct queries after 1,944 and 4,043 tokens (121.3 and 105.2 tokens/s). These two original-Daily outputs first diverged at the 47th generated token. One run per branch mode is insufficient to attribute the difference to the code or to establish a quality or latency improvement.

The CPU schedule regression can be run from a C++17 compiler prompt using `python tests/prefill/loop_schedule_test.py --cxx cl` (or `--cxx c++`).

## Adapter and verifier corrections on the same SQL prompt

The GDN value-head reorder from [PR 4](https://github.com/alesha-pro/Strata/pull/4) is in `e3896d304`. The verify-window reduction change from [PR 8](https://github.com/alesha-pro/Strata/pull/8) is in `25909f195`. On the 3080 Ti, 2080 Ti and 3060, `loop_window_test` detected a bitwise difference at eight rows before the second change. After it, row widths 1 through 16 matched single-row results, and the 24-row prefill chunk passed its FP32 tolerance.

Each cell below describes one generation using the same 155-token input and adapter, T2, MTP spec 4, Daily suffix/lookup and the same three-card peer placement. SQLite evaluated every final query on the five fixed fixtures and 200 additional generated event histories. Decode time excludes startup and prefill.

| Expert pack | PR 4 fixtures | Output tokens | Decode tok/s | PR 4 + 8 fixtures | Output tokens | Decode tok/s |
|---|---:|---:|---:|---:|---:|---:|
| IQ3_XXS | 29/205 | 2,212 | 26.6 | 205/205 | 2,171 | 31.9 |
| IQ2_XS | 205/205 | 2,394 | 33.8 | 98/205 | 2,982 | 35.4 |
| Gyro-S v2 | 37/205 | 1,348 | 36.0 | 205/205 | 2,116 | 36.1 |

With both patches Gyro-S recorded the state transition that closes each interval. IQ2_XS lost intervals when the first event for a unit was a start. General coding quality and reproducibility require repeated generations on independent prompts. The primary GPU cached 2,075, 2,912 and 3,541 of 24,576 layer-expert pairs for IQ3, IQ2 and Gyro respectively. The two peers held 12,000 and 3,300 pairs in each three-GPU run. The expert arenas alone measured 39.97, 33.02 and 24.02 GiB.

Moving all 15,300 remote Gyro-S slots to the 2080 Ti kept 18,841 pairs resident in total. With both patches and the same prompt, decode increased from 36.1 to 63.6 tok/s. The two-GPU answer passed 205/205 and used 4,064 tokens. Time from prefill to completed answer was 66.4 s on two GPUs and 60.9 s on three. The two runs emitted 3.48 and 3.43 tokens per verifier window respectively. Mean decode time per window was 54.7 ms and 94.9 ms.
