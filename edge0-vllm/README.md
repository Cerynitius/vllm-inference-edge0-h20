# edge0-vllm (as deployed on the H20)

vLLM plugin that serves Edge0-145B-NVFP4, from [andynoodles/edge0-vllm](https://github.com/andynoodles/edge0-vllm)
(MIT, see `LICENSE`). This copy is the one the H20 production server runs: ported to vLLM 0.34, with the INT8 prefill
path (`int8_prefill.py`), compressed-key cache sizing (`qsa_ckey.py`) and a `memfd_create` shim added.

- `plugin/` - the `edge0_vllm` package (`pip install -e plugin`)
- `convert/` - checkpoint converter ([docs/CONVERT.md](docs/CONVERT.md))
- `docs/` - design, model spec and plugin notes from upstream
