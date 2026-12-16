"""Blind post-generation bookkeeping, for future use only. No model dependency."""
from dataclasses import dataclass

@dataclass(frozen=True)
class Generation:
    text: str
    length: int
    eos: bool
    truncated: bool
    repeated: bool
    error: bool
    @property
    def failed(self):
        return self.error or not self.eos or self.truncated or self.repeated or not self.text.strip()

def inspect_tokens(tokens, eos_id, decode, *, error=False, max_tokens=2048):
    """Pass generated tokens only, with any post-EOS right padding still present.
    decode must keep special tokens and disable tokenization-space cleanup.
    """
    ids=list(tokens)
    if len(ids)>max_tokens or eos_id is None or not isinstance(error,bool):
        raise ValueError('bad generation metadata')
    seen=eos_id in ids
    if seen:
        ids=ids[:ids.index(eos_id)+1]
    text=decode(ids)
    if seen:
        suffix=decode([eos_id])
        if not suffix or not text.endswith(suffix):
            raise ValueError('inconsistent EOS decoding')
        text=text[:-len(suffix)]
    grams=[tuple(ids[i:i+31]) for i in range(len(ids)-30)]
    return Generation(text,len(ids),seen,len(ids)==max_tokens and not seen,
                      len(grams)!=len(set(grams)),error)
