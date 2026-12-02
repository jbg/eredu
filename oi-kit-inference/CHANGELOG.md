# Changelog

## 0.2.0

The facade exposes workload-aware decision planning and reusable loaded decision models. Generation reads embedded GGUF sampling defaults when the generation sidecar is absent. Public planning and backend interfaces use the 0.2 contracts.

## 0.1.1

Text model loading uses less debug stack during plan selection. The MLX selection path runs on a 2 MiB worker in the subprocess regression test. [#87](https://github.com/aaif-goose/oi-kit-inference/pull/87)
