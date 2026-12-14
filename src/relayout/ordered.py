# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A set that iterates in insertion order, on either DaCe flavour (spcl's dace has no ``dace.ordered``)."""

from collections.abc import Iterable, Iterator, MutableSet

__all__ = ["OrderedSet"]


class OrderedSet[T](MutableSet[T]):
    """A set that iterates in insertion order; re-adding a member keeps its place."""

    def __init__(self, items: Iterable[T] = ()) -> None:
        self.members: dict[T, None] = {}
        for item in items:
            self.members[item] = None

    def __contains__(self, item: object) -> bool:
        return item in self.members

    def __iter__(self) -> Iterator[T]:
        return iter(self.members)

    def __len__(self) -> int:
        return len(self.members)

    def add(self, value: T) -> None:
        self.members[value] = None

    def discard(self, value: T) -> None:
        self.members.pop(value, None)
