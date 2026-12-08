"""QuantCliff-128K benchmark generation, verification, export, and evaluation pipeline.

Strictly eval_only (canary: QUANTCLIFF_128K_EVAL_ONLY_CANARY_202612).
"""

from .config import (
    ANTHROPIC_API_VERSION,
    EVAL_ONLY_CANARY,
    HAIKU_MODEL,
    INFERENCE_GEO,
    OPUS_MODEL,
    SONNET_MODEL,
)

__all__ = [
    "ANTHROPIC_API_VERSION",
    "EVAL_ONLY_CANARY",
    "HAIKU_MODEL",
    "INFERENCE_GEO",
    "OPUS_MODEL",
    "SONNET_MODEL",
]
