"""Re-export the package version. ``kernel_inference.version`` is torch-free (the package ``__init__``
imports nothing but this), so this stays within the daemon's §2 import budget."""

from __future__ import annotations

from kernel_inference.version import __version__ as DAEMON_VERSION

__all__ = ["DAEMON_VERSION"]
