"""Copies for a workflow's own code, also of values that cannot all be copied."""

import logging
import threading
from collections import deque
from typing import Any
from xml.etree import ElementTree

import pytest

from qontinui.action_executors.private_copy import PrivateCopier


class Refused:
    def __deepcopy__(self, _memo: Any) -> Any:
        raise TypeError("cannot be copied")


def test_references_between_values_are_kept():
    shared = [1]
    copier = PrivateCopier()

    first, second = copier.copy({"a": shared}), copier.copy((shared, 2))

    assert first["a"] is second[0]
    assert first["a"] == [1]
    assert first["a"] is not shared


@pytest.mark.parametrize("container", [list, tuple, set])
def test_only_what_cannot_be_copied_is_shared(container: Any):
    lock = threading.Lock()
    value = {"items": container([lock]), "list": [1], "nested": ([2], lock)}

    copied = PrivateCopier().copy(value)

    assert copied == value
    assert copied["items"] is not value["items"]
    assert copied["list"] is not value["list"]
    assert copied["nested"][0] is not value["nested"][0]
    assert copied["nested"][1] is lock


def test_a_value_that_contains_itself_and_a_lock():
    value: list[Any] = [threading.Lock()]
    value.append(value)

    copied = PrivateCopier().copy(value)

    assert copied is not value
    assert copied[1] is copied
    assert copied[0] is value[0]


def test_values_that_are_written_in_c_are_copied():
    element = ElementTree.fromstring("<a><b/></a>")
    copier = PrivateCopier()

    copied = copier.copy({"element": element, "queue": deque([[1]])})
    copied["element"].append(ElementTree.Element("c"))

    assert len(element) == 1
    assert len(copied["element"]) == 2
    # Also where something beside it cannot be copied
    beside = copier.copy([element, threading.Lock()])
    assert beside[0] is copied["element"]


def test_a_class_can_ask_for_what_was_copied_before():
    class Node:
        copies = 0

        def __deepcopy__(self, memo: dict[int, Any]) -> Any:
            if id(self) in memo:
                return memo[id(self)]
            Node.copies += 1
            memo[id(self)] = Node()
            return memo[id(self)]

    node = Node()
    copier = PrivateCopier()

    assert copier.copy([node])[0] is copier.copy((node, [node]))[0]
    assert Node.copies == 1


def test_what_a_failed_attempt_left_is_not_used():
    # Deepcopy notes the list as copied before it gets to what it cannot copy
    items = [1, Refused(), 2]
    copier = PrivateCopier()

    assert copier.copy({"items": items})["items"] == items
    assert copier.copy([items])[0] == items


@pytest.mark.parametrize("other", [None, threading.Lock()], ids=["", "failing"])
def test_another_value_at_the_same_address_is_another_value(other: Any):
    copier = PrivateCopier()
    addresses = set()
    numbers = []

    for number in range(100):
        value = [number, other]
        addresses.add(id(value))
        numbers.append(copier.copy(value)[0])
        del value

    assert numbers == [*range(100)]
    # The copier keeps them for that
    assert len(addresses) == 100


def test_each_type_that_is_shared_is_named_once(caplog: pytest.LogCaptureFixture):
    with caplog.at_level(logging.WARNING):
        PrivateCopier().copy([[threading.Lock(), Refused()] for _ in range(20)])

    assert sorted(record.getMessage().split(",")[0] for record in caplog.records) == [
        "Code shares every Refused",
        "Code shares every lock",
    ]


def test_the_work_grows_with_the_values_and_not_with_their_square(
    monkeypatch: pytest.MonkeyPatch,
):
    """Many values that cannot be copied must not each cost a look at all others."""
    read = 0

    class Counting(dict[int, Any]):
        def __iter__(self) -> Any:
            nonlocal read
            read += len(self)
            return super().__iter__()

    copier = PrivateCopier()
    memo = Counting()
    monkeypatch.setattr(copier, "_memo", memo)

    copier.copy([Refused() for _ in range(200)])

    assert len(memo) >= 200
    assert read < 2000
