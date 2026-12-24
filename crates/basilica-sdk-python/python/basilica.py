"""Deprecated alias of the Templar SDK, which is now imported as ``tplr``.

This is deliberately a single top-level module, not a ``basilica/`` package
directory: basilica-sdk <= 0.36 owned every file under ``basilica/``, and pip
removes an old distribution's files *after* installing its new dependencies
(``pip install -U basilica-sdk`` installs tplr-sdk, then uninstalls
basilica-sdk 0.36). A path no older wheel ever shipped cannot be deleted by
that uninstall. While an old ``basilica/`` package is still installed next to
tplr-sdk it takes precedence over this module, so nothing changes until it is
removed.

``import basilica`` returns the ``tplr`` package itself and
``from basilica.<sub> import X`` resolves to ``tplr.<sub>``, so existing code
keeps working unchanged. New code should use ``import tplr``. See
``tplr._compat`` for how the alias works and how to silence its
``DeprecationWarning``.
"""

from typing import TYPE_CHECKING

if TYPE_CHECKING:  # editors and type checkers see the tplr surface
    from tplr import *  # noqa: F401,F403
else:
    from tplr._compat import install_basilica_alias as _install

    _install()
    del _install
