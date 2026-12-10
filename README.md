# Speculative decoding harness

## What it is

Check the speculative sampler against a known CPU distribution or benchmark draft and target models with llama.cpp.

## How to run

Run from the repo root with CMake 3.20+ and a C++20 compiler.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
./build/speculative-decoding
```

## Reference

[Sampling algorithm, llama.cpp setup, and benchmark results](docs/reference.md)
