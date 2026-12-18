"""Compatibility shims for third-party models shipped against older transformers.

Kept in one place, applied explicitly, and loud about what it does. A silent
compatibility layer is how a judge ends up being evaluated in a configuration
its authors never shipped, which would make any result about it meaningless.
"""

from __future__ import annotations

import re

_UNEXPECTED = re.compile(r"Unexpected keyword argument (\w+)")
_patched = False


def allow_unknown_processor_kwargs(verbose: bool = True) -> bool:
    """Restore transformers 4.x behaviour of storing unknown processor kwargs.

    Why this is needed, and why it is faithful rather than a workaround.

    transformers 5.x made `ProcessorMixin.__init__` reject keyword arguments it
    does not recognise. Molmo2's shipped processor declares its own options
    explicitly and forwards them to `super().__init__()`:

        def __init__(self, ..., image_use_col_tokens: Optional[bool] = True, ...):
            super().__init__(..., image_use_col_tokens=image_use_col_tokens, ...)

    and then reads them back off itself later (`if self.image_use_col_tokens:`).
    Under 4.x the base class absorbed them as attributes and the reads worked.
    Under 5.x the constructor raises and the model cannot be loaded at all.

    So the options are stored as attributes here, which is exactly what the
    processor's own code expects to find. Dropping them instead would let the
    model load while silently changing how images are tokenised — the model
    would run in a configuration its authors never shipped, and any number we
    reported for it would be about our misconfiguration rather than about the
    model. That is the failure mode this project has spent most of its effort
    avoiding, so it is worth being explicit: absorbing is correct here precisely
    because the downstream code reads the attribute.

    Idempotent. Returns True if the patch was installed by this call.
    """
    global _patched
    if _patched:
        return False
    try:
        from transformers.processing_utils import ProcessorMixin
    except ImportError:
        return False

    original = ProcessorMixin.__init__

    def __init__(self, *args, **kwargs):
        absorbed = {}
        while True:
            try:
                original(self, *args, **kwargs)
                break
            except TypeError as e:
                m = _UNEXPECTED.search(str(e))
                # Only intercept the specific "unknown kwarg" rejection, and only
                # for a kwarg we actually passed. Any other TypeError is a real
                # error and must propagate.
                if not m or m.group(1) not in kwargs:
                    raise
                absorbed[m.group(1)] = kwargs.pop(m.group(1))
        for k, v in absorbed.items():
            setattr(self, k, v)
        if absorbed and verbose:
            print(f"  [compat] processor kwargs stored as attributes "
                  f"(transformers 4.x behaviour): {sorted(absorbed)}", flush=True)

    ProcessorMixin.__init__ = __init__
    _patched = True
    return True
