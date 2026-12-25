# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""Public backend registry API (see :mod:`hartigan._backends` for details)."""

from ._backends import (
    BACKEND_INTERFACE,
    Backend,
    BackendResult,
    CPUBackend,
    get_backend,
    list_backends,
    register_backend,
    select_backend,
)

__all__ = [
    "BACKEND_INTERFACE",
    "Backend",
    "BackendResult",
    "CPUBackend",
    "get_backend",
    "list_backends",
    "register_backend",
    "select_backend",
]
