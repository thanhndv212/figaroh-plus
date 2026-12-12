"""Deprecated alias of :mod:`figaroh.identification.physical_fit`.

The direct LMI effort fit and its companions were promoted to a public
module. Importing this name returns that very module object, so every name
(including the private helpers) resolves identically and monkeypatching
through either name is equivalent.

Deprecated in 1.3 (#269, plan item Q2.5) and removed in 2.0: import
:mod:`figaroh.identification.physical_fit` instead.
"""

import sys
import warnings

from figaroh.identification import physical_fit as _pf

# stacklevel=2 names the importing code: the warnings module skips the
# importlib bootstrap frames in between. Python caches the module after the
# first import, so the warning fires once per process.
warnings.warn(
    "figaroh.identification._physical_comparator is deprecated and will be "
    "removed in 2.0; import figaroh.identification.physical_fit instead.",
    DeprecationWarning,
    stacklevel=2,
)

sys.modules[__name__] = _pf
