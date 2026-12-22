"""Parallel encode of one long text prompt with ids identical to tokenizer(text)["input_ids"].

Reuses sglang's parallel_prompt_encode plan (added-token cuts, rayon encode_batch). sglang only
enables intra-text cut points for the GLM/Llama-3 Split regex without a normalizer; the
K2-Horizon tokenizer uses the same regex with letter runs extended by \\p{M}/ZWNJ/ZWJ and an
NFC normalizer. The ASCII cut points ("letter|space letter", "\\n|letter") stay pre-token
boundaries for it: both neighbours are ASCII letters/space/newline, which are NFC starters that
never compose across the cut and are not marks, so no letter run and no NFC composition spans
the cut. Specials added by the post-processor must be a pure prefix (checked once)."""
import json
import logging
from itertools import chain

logger = logging.getLogger(__name__)

_K2_REGEX = (
    "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?(?:\\p{L}|\\p{M}|\\u200C|\\u200D)+|"
    "\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"
)
_state = {}


def _k2_cut_safe(cfg):
    pre = cfg.get("pre_tokenizer") or {}
    subs = pre.get("pretokenizers") if pre.get("type") == "Sequence" else None
    if not subs or len(subs) != 2:
        return False
    split, bl = subs
    model = cfg.get("model") or {}
    norm = cfg.get("normalizer")
    return (
        (norm is None or norm == {"type": "NFC"})
        and split.get("type") == "Split"
        and split.get("pattern") == {"Regex": _K2_REGEX}
        and split.get("behavior") == "Isolated"
        and not split.get("invert")
        and bl.get("type") == "ByteLevel"
        and not bl.get("add_prefix_space")
        and not bl.get("use_regex")
        and model.get("type") == "BPE"
        and model.get("dropout") is None
    )


def _setup(tokenizer):
    key = id(tokenizer)
    if key in _state:
        return _state[key]
    res = None
    try:
        from sglang.srt.entrypoints.openai import parallel_prompt_encode as PP

        plan = PP._plan_for(tokenizer)
        if plan is not None:
            backend, _, pattern, npattern, intra = plan
            if intra is None and _k2_cut_safe(json.loads(backend.to_str())):
                intra = PP._INTRA_CUT
            probe = "Hello world, this is a probe sentence.\nSecond line 123."
            empty = tokenizer.encode("")
            if intra is not None and tokenizer.encode(probe) == empty + tokenizer.encode(
                probe, add_special_tokens=False
            ):
                res = (backend, pattern, npattern, intra, empty, PP.split_prompt)
    except Exception as e:  # pragma: no cover
        logger.warning("k2h parallel tokenize disabled: %s", e)
    _state[key] = res
    return res


def par_encode(tokenizer, text):
    """Return ids == tokenizer.encode(text) (add_special_tokens=True), or None to fall back."""
    st = _setup(tokenizer)
    if st is None:
        return None
    backend, pattern, npattern, intra, prefix, split_prompt = st
    if backend.truncation is not None or backend.padding is not None:
        return None
    chunks = split_prompt(text, pattern, npattern, intra)
    if len(chunks) < 2:
        return None
    enc = backend.encode_batch(chunks, add_special_tokens=False)
    return prefix + list(chain.from_iterable(e.ids for e in enc))
