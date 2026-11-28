# Speculative decoding harness

## What it is

Try speculative decoding with a CPU fixture or benchmark draft and target models with llama.cpp.

## How to run

Run from the repo root with CMake 3.20+ and a C++20 compiler.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
./build/speculative-decoding
```

## Other things

[Sampler details, llama.cpp setup, and benchmarks](docs/reference.md)
