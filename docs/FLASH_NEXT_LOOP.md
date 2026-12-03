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
