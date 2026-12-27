"""Copies for a workflow's own code, also of values that cannot all be copied."""

import logging
import threading
from typing import Any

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
