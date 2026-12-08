"""Merge isolated staged experiment modules with the pinned repository package."""

from pkgutil import extend_path

__path__ = extend_path(__path__, __name__)
