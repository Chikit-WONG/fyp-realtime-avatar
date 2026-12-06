"""Generate an opt-in short-audio BF16 FlashAttention worker experiment."""


def patch_source(original):
    prefix = '''import os
_AUDIO_FLASH_BF16 = os.environ.get("LIVEACT_AUDIO_FLASH_BF16", "0") == "1"
'''
    old = "        if USE_SAGEATTN and sageattn is not None:\n"
    new = '''        if (_AUDIO_FLASH_BF16 and q.dtype == torch.bfloat16
                and q.shape[-1] == 128 and encoder_k.shape[-2] == 32):
            x = torch.ops.aten._scaled_dot_product_flash_attention.default(
                q, encoder_k, encoder_v, 0.0, False)[0]
        elif USE_SAGEATTN and sageattn is not None:
'''
    if original.count(old) != 1:
        raise ValueError("audio attention dispatch changed")
    return prefix + original.replace(old, new)
