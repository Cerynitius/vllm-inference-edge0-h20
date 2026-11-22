"""QSA compressed-key cache sized to fill the hybrid page (``EDGE0_QSA_CKEY_FILL=1``, default off).

vLLM's hybrid KV cache gives every group the same page size (here the QSA attention page: block_size x 2 x kv_heads x
head_dim x 1 B). The QSA compressed-key cache (MLAAttentionSpec, one 128-wide row per 4 tokens) is declared with the
attention block size, so its page holds block_size/4 rows (~100 KB) inside a ~3.3 MB page: ~97 % of every block is
unused and a 256K request pins as many blocks for it as for the attention KV. The indexer addresses this cache only
through ``kv_cache_spec.num_states`` (storage_block_size), so a larger block_size that exactly fills the page is a pure
layout change: same rows, same slot arithmetic, ~30x fewer blocks.
"""
from __future__ import annotations

import os

ENABLED = os.environ.get("EDGE0_QSA_CKEY_FILL", "0") == "1"
_installed = False


def install(log) -> None:
    global _installed
    if not ENABLED or _installed:
        return
    from dataclasses import replace
    from vllm.models.qwen4_exp.common import qsa_indexer as qi
    cls = qi.QSACompressedKeyCache
    _spec = cls.get_kv_cache_spec

    def get_kv_cache_spec(self, vllm_config):
        spec = _spec(self, vllm_config)
        hf = vllm_config.model_config.hf_config
        bs = vllm_config.cache_config.block_size
        kv_bytes = 1 if str(vllm_config.cache_config.cache_dtype).startswith("fp8") else 2
        target = bs * 2 * int(hf.num_key_value_heads) * int(hf.head_dim) * kv_bytes     # QSA attention page
        page = spec.page_size_bytes
        if page <= 0 or target % page or target // page <= 1:
            log.warning(f"edge0 QSA ckey fill: page {page} does not divide attention page {target}; unchanged")
            return spec
        f = target // page
        # EDGE0_QSA_CKEY_MAXF caps the factor: with prefix caching every group's block size sets the hit granularity
        # (hits are multiples of the largest block); 16x -> 51200-token hits, 8x -> 25600 (11-22 trade-off).
        maxf = int(os.environ.get("EDGE0_QSA_CKEY_MAXF", "0") or 0)
        if maxf > 0:
            f = max(1, min(f, maxf))
        new = replace(spec, block_size=spec.block_size * f)
        log.info(f"edge0 QSA ckey fill: compressed-key block_size {spec.block_size} -> {new.block_size} "
                 f"(page {page} -> {new.page_size_bytes} B, attention page {target} B)")
        return new

    cls.get_kv_cache_spec = get_kv_cache_spec
    _installed = True
    log.info("edge0: QSA compressed-key cache page fill installed")
