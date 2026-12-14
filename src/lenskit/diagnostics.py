# This file is part of LensKit.
# Copyright (C) 2018-2023 Boise State University.
# Copyright (C) 2023-2026 Drexel University.
# Licensed under the MIT license, see LICENSE.md for details.
# SPDX-License-Identifier: MIT

"""
Warning and error classes and general LensKit diagnostic code.
"""

from os import fspath
from pathlib import Path

_lk_root = Path(__file__).parent


def lenskit_source_prefix(*mod: str) -> tuple[str, ...]:
    """
    Return LensKit source prefixes suitable for ``skip_file_prefixes``
    in :func:`warnings.warn`.
    """
    paths = tuple(fspath(_lk_root / m) for m in mod)
    if not paths:
        paths = (fspath(_lk_root),)
    return paths


class DataWarning(UserWarning):
    """
    Warning raised for detectable problems with input data.
    """


class DataError(Exception):
    """
    Error raised for detectable problesms with input data.
    """


class FieldError(KeyError):
    """
    The requested field does not exist.
    """

    def __init__(self, entity, field):
        super().__init__(f"{entity}[{field}]")


class ConfigWarning(UserWarning):
    """
    Warning raised for detectable problems with component configurations.
    """


class TypecheckWarning(UserWarning):
    "Warnings for runtime type check failures."


class PipelineError(Exception):
    """
    Pipeline configuration errors.

    .. note::

        This exception is only to note problems with the pipeline configuration
        and structure (e.g. circular dependencies).  Errors *running* the
        pipeline are raised as-is.
    """


class PipelineWarning(Warning):
    """
    Pipeline configuration and setup warnings.  We also emit warnings to the
    logger in many cases, but this allows critical ones to be visible even if
    the client code has not enabled logging.

    .. note::

        This warning is only to note problems with the pipeline configuration
        and structure (e.g. circular dependencies).  Errors *running* the
        pipeline are raised as-is.
    """
