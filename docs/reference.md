# Speculative decoding harness

Run the commands in this guide from the repository root.

A draft model proposes a window of tokens. For each proposal, the target needs a distribution over the next token. It also needs one bonus distribution. A transformer can produce those distributions in one forward pass over the window. The C++ sampler accepts each proposal with probability `min(1, p(token)/q(token))`, where `p` is the target distribution and `q` is the draft distribution. On rejection it samples from the normalized positive part of `p - q`. If every proposal passes, it draws one more token from the target. The accepted prefix and the new token become the next context. [Leviathan et al.](https://arxiv.org/abs/2211.17192)

## CPU fixture

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
./build/speculative-decoding
./build/speculative-decoding 500 256 8
```

Two models with a vocabulary of four tokens exercise the sampler. The target depends on the previous two tokens. The fixture evaluates each target distribution serially and reports logical target requests and actual target positions separately. Wall time covers sequence generation and excludes histogram collection. The two samplers alternate execution order and use independent seeded random streams.

For the [recorded run](../evidence/fixture-5000-128-4.csv), each sampler emitted 640,000 tokens. Speculation reduced logical target requests from 640,000 to 164,731 while increasing serial target positions to 810,775. Autoregressive generation took 32.04 ms. Speculative generation took 68.47 ms.

The evaluator computes the exact probabilities for prefixes of three tokens under the target model and compares them to one prefix per trial. It also reports weighted total variation for the empirical probabilities of the next token given the previous two. The recorded joint prefix error was 0.03231 for the baseline and 0.03223 for speculation. These checks compare finite samples with a known distribution.

## 2B draft and 70B target with llama.cpp

The optional C++ HTTP client needs libcurl development files. CMake uses an installed nlohmann/json package or fetches version 3.12.0. Use `llama-server` with CUDA support and check that its help includes `--spec-draft-sampling`. Set `TARGET_GGUF` to a 70B checkpoint and `DRAFT_GGUF` to a roughly 2B checkpoint with the same vocabulary and token ID mapping. Choose quantization and GPU layers to fit your hardware. [`llama-server` options](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md)

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DENABLE_LLAMA_SERVER=ON
cmake --build build

# Start this in a separate terminal for the baseline.
llama-server -m "$TARGET_GGUF" --host 127.0.0.1 --port 8080 -ngl all --spec-type none
```

Capture the baseline when the server is ready.

```sh
./build/speculative-decoding --server http://127.0.0.1:8080 'Explain continuous batching.' 256 > baseline.json
```

Stop the baseline server to free the target's memory. Then start the speculative server.

```sh
# Start this in a separate terminal for the speculative run.
llama-server -m "$TARGET_GGUF" -md "$DRAFT_GGUF" --host 127.0.0.1 --port 8080 \
  -ngl all -ngld all --spec-type draft-simple --spec-draft-n-max 4 --spec-draft-sampling probabilistic
```

```sh
./build/speculative-decoding --server http://127.0.0.1:8080 'Explain continuous batching.' 256 > speculative.json
jq '.timings' baseline.json speculative.json
```

The server drafts and verifies tokens. The client saves completion timings and writes total request latency to stderr. Warm both configurations and repeat over several prompts. Record accepted proposals, generation tokens per second, prompt characteristics, and VRAM to assess speedup on your hardware.

## Pair requests across two servers

If both configurations fit concurrently, start the baseline and speculative servers on different loopback ports. Use corresponding hardware allocations and the same target checkpoint and context. The client runs one warmup per server and alternates which server goes first in each measured pair. Each request uses greedy decoding at temperature 0, the same prompt and token budget, disabled prompt caching, and EOS suppression.

```sh
./build/speculative-decoding --compare http://127.0.0.1:8080 http://127.0.0.1:8081 \
  'Once upon a time, there was a little dog' 64 9 > paired.csv
```

Each CSV row records the pair's prefill time, decode time and rate reported by llama.cpp, client completion time, and drafted and accepted token counts. Decode speedup divides the speculative rate by the baseline rate for that pair.

The client requests `return_tokens`. Both endpoints must return the same raw token IDs and decoded text at warmup and on every measured request. If the IDs or text change from warmup, the run stops before writing CSV. Context truncation, missing or malformed IDs, mismatched token counts, reported reuse of the prompt cache, baseline draft activity, and missing or invalid speculative counts also stop the run. Check the server launch flags and checkpoint hashes separately when comparing hardware.

With the local TinyStories setup below, [nine alternating greedy pairs](../evidence/tinystories-paired-9.csv) passed the decoded content check used at the time. These records predate the token ID check. Median server decode rates were 1,215.63 tok/s for the baseline and 771.03 tok/s for speculation. The median speedup across pairs was 0.622×, with 441 of 477 proposed tokens accepted. Both processes stayed resident on the same Apple M3 Pro while the client issued each request sequentially.

## Measured local transformer pair

The [seven recorded requests per mode](../evidence/tinystories-loopback.csv) used the command for one server at temperature 0.7. They ran llama.cpp `b12810` / `ca123ba76` on an Apple M3 Pro. The target was the F32 `stories15M.gguf` TinyStories checkpoint (24.4M total parameters as reported by llama.cpp). The draft was the same checkpoint calibrated to Q4_K_M, with the matching tokenizer. The [calibration project](https://github.com/Sai-Adarsh/fp4-calibration) records its input hashes and corpus recipe.

Both configurations used one slot, four threads, a context of 128 tokens, and zero offloaded model layers. The speculative run drafted up to four tokens and used probabilistic verification. After one warmup, both configurations used the same prompt of 11 tokens and generated 64 tokens with EOS suppression.

| Mode | Server decode tok/s, median | Client completion ms, median | Draft accepted |
|---|---:|---:|---:|
| Autoregressive | 1,180.86 | 58.64 | No draft |
| Speculative | 1,038.85 | 64.39 | 350 / 350 |

The speculative run accepted all 350 proposals and had about 12% lower median decode throughput. This result covers one prompt and one fixed seed on TinyStories. The 2B/70B CUDA run remains unmeasured.

Reproduce the local shape with the server commands above, changing target flags to `-ngl 0 -c 128 -t 4 -tb 4 -np 1` and draft flags to `-ngld 0 -td 4 -tbd 4`. Discard one warmup per configuration, then repeat the request.

```sh
./build/speculative-decoding --server http://127.0.0.1:8080 \
  'Once upon a time, there was a little dog' 64 --ignore-eos
```

The client writes the full server JSON to stdout and the total request time in milliseconds to stderr. Compare `timings.predicted_per_second`, `timings.draft_n`, and `timings.draft_n_accepted`. Use the SHA-256 hashes below to identify the measured files.

- F32 target `61b50d457809a5194818fd22e6724b456cd7bb9a6264c52c8110684c53f3704a`
- Q4_K_M draft `38bf32ea3054a7badf42b0374b61442cfbf2c8c3d4f2d89568a903bd863e4828`

## Tests and coverage

```sh
cmake -S . -B build -DENABLE_LLAMA_SERVER=ON -DBUILD_TESTING=ON
cmake --build build
ctest --test-dir build --output-on-failure
```

The fixture test checks token accounting, accepted and rejected proposals, and joint error across emitted sequences. Local HTTP fixtures check request escaping, EOS suppression, timing response passthrough, and response failures. The paired test verifies greedy sampling, request order, equivalent JSON encodings of the same text, and matching token IDs. Shortened or divergent output, shared changes to text or token IDs after warmup, missing or malformed token IDs, and invalid draft activity must fail without emitting CSV. The tests use no model downloads or external services.

Exercise both configurations for merged line and branch coverage on macOS.

```sh
cov_dir=$(mktemp -d)
mkdir "$cov_dir/raw"
for enabled in ON OFF; do
  cmake -S . -B "$cov_dir/$enabled" -DCMAKE_BUILD_TYPE=Debug \
    -DENABLE_LLAMA_SERVER="$enabled" \
    -DCMAKE_CXX_FLAGS="-fprofile-instr-generate -fcoverage-mapping" \
    -DCMAKE_EXE_LINKER_FLAGS="-fprofile-instr-generate"
  cmake --build "$cov_dir/$enabled"
  LLVM_PROFILE_FILE="$cov_dir/raw/%m-%p.profraw" ctest --test-dir "$cov_dir/$enabled" --output-on-failure
done
xcrun llvm-profdata merge -sparse "$cov_dir"/raw/*.profraw -o "$cov_dir/merged.profdata"
xcrun llvm-cov report "$cov_dir/ON/speculative-decoding" \
  -object "$cov_dir/OFF/speculative-decoding" -instr-profile "$cov_dir/merged.profdata" \
  main.cpp llama_client.cpp
```

The two builds covered 426 of 430 production lines (99.07%) and 204 of 224 branches (91.07%). The uncovered lines handle libcurl initialization and failures to allocate the response buffer.
