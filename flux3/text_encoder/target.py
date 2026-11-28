from __future__ import annotations

from flux2.text_encoder.target import _TEXT_ENCODER_LOW_SUFFIXES

# Output layers 4..32 are used, so layers 0..32 are enough.
_NUM_LAYERS = 33
_LAYER_PREFIX = "model.language_model.layers."

# The quant file keeps only the language model, layers 0..32. The final norm
# and layers 33..35 are not used, so they are left out.
_FLUX3_TEXT_ENCODER_INCLUSION_PREFIX = "model.language_model."
_FLUX3_TEXT_ENCODER_EXCLUSION_PREFIXES = (
    "model.language_model.layers.33.",
    "model.language_model.layers.34.",
    "model.language_model.layers.35.",
    "model.language_model.norm.",
)

# The residual writes get the top rank. `o_proj` writes back to the residual
# stream but carries less signal than `down_proj`, so it takes the bottom rank.
_RANK_1_SUFFIXES = (
    "self_attn.v_proj.weight",
    "mlp.down_proj.weight",
)

_RANK_3_SUFFIXES = ("self_attn.o_proj.weight",)

# The embedding table stays at q8 in every preset. It is read at full width by
# the first layer, and it is the one table that is not part of a rank.
_Q8_TARGETS = ("model.language_model.embed_tokens.weight",)

_BF16_SUFFIXES = (
    "input_layernorm.weight",
    "post_attention_layernorm.weight",
    "self_attn.q_norm.weight",
    "self_attn.k_norm.weight",
)


def _build_flux3_text_encoder_target_tensors() -> dict[str, list[str]]:
    rank_1: list[str] = []
    rank_2: list[str] = []
    rank_3: list[str] = []
    bf16: list[str] = []

    for layer_idx in range(_NUM_LAYERS):
        layer_prefix = f"{_LAYER_PREFIX}{layer_idx}."
        for suffix in _RANK_1_SUFFIXES:
            rank_1.append(layer_prefix + suffix)
        for suffix in _TEXT_ENCODER_LOW_SUFFIXES:
            rank_2.append(layer_prefix + suffix)
        for suffix in _RANK_3_SUFFIXES:
            rank_3.append(layer_prefix + suffix)
        for suffix in _BF16_SUFFIXES:
            bf16.append(layer_prefix + suffix)

    return {
        "rank_1": rank_1,
        "rank_2": rank_2,
        "rank_3": rank_3,
        "bf16": bf16,
        "q8": list(_Q8_TARGETS),
    }
