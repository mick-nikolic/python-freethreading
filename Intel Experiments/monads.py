"""
Writer and Either monads used in experiment 3.

Writer[T] pairs a computed value with an accumulated log. Parallel
threads return Writer instances as plain return values; the main thread
calls merge_writers to collect all values and concatenate all logs in a
single pass — no shared mutable object, no lock.

Log accumulation is a monoid: list concatenation is associative, so
partial logs can be combined in any order without changing the result.

Either[E, T] provides structural fault tolerance. Right(value)
represents success; Left(error) represents failure.
"""

from __future__ import annotations
from typing import TypeVar, Generic, Callable, Optional

T = TypeVar('T')
U = TypeVar('U')
E = TypeVar('E')


class Writer(Generic[T]):
    """
    Pairs a value with an accumulated log.

    map applies a pure function to the value, preserving the log.
    bind sequences computations that themselves produce Writer pairs,
    concatenating logs as the chain grows. pure lifts a plain value
    into Writer with an empty log.
    """

    def __init__(self, value: T, log: Optional[list[str]] = None) -> None:
        self._value = value
        self._log: list[str] = [] if log is None else list(log)

    @property
    def value(self) -> T:
        return self._value

    @property
    def log(self) -> list[str]:
        return list(self._log)

    @classmethod
    def pure(cls, value: T) -> 'Writer[T]':
        """Lift a plain value into Writer with an empty log."""
        return cls(value, [])

    @staticmethod
    def tell(message: str) -> 'Writer[None]':
        """Produce a Writer carrying no value but one log entry."""
        return Writer(None, [message])

    def map(self, f: Callable[[T], U]) -> 'Writer[U]':
        """Apply a pure function to the value; log is unchanged."""
        return Writer(f(self._value), self._log)

    def bind(self, f: Callable[[T], 'Writer[U]']) -> 'Writer[U]':
        """
        Sequence a Writer-returning computation, concatenating logs.

        Args:
            f: Function from T to Writer[U].

        Returns:
            Writer whose value is f(self.value).value and whose log
            is self.log + f(self.value).log.
        """
        nxt = f(self._value)
        if not isinstance(nxt, Writer):
            raise TypeError("Writer.bind expects a function returning Writer")
        return Writer(nxt._value, self._log + nxt._log)

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, Writer)
            and self._value == other._value
            and self._log == other._log
        )

    def __repr__(self) -> str:
        return f"Writer(value={self._value!r}, log={self._log!r})"


def merge_writers(writers: list[Writer]) -> tuple[list, list[str]]:
    """
    Collect values and concatenate logs from a list of Writer instances.

    No shared object, no lock acquisition per result. The merge is
    O(n) in writers and O(m) in total log entries. Input order is preserved.

    Args:
        writers: List of Writer instances returned by parallel workers.

    Returns:
        (values, combined_log)
    """
    values = [w.value for w in writers]
    combined_log = [entry for w in writers for entry in w.log]
    return values, combined_log


class Either(Generic[E, T]):
    """Base class for Left and Right."""


class Left(Either):
    """Represents a failed computation carrying an error value."""

    def __init__(self, error: object) -> None:
        self.error = error

    def __repr__(self) -> str:
        return f"Left({self.error!r})"


class Right(Either):
    """Represents a successful computation carrying a result value."""

    def __init__(self, value: object) -> None:
        self.value = value

    def __repr__(self) -> str:
        return f"Right({self.value!r})"


def is_right(e: Either) -> bool:
    """Return True if e is a successful Right value."""
    return isinstance(e, Right)


def is_left(e: Either) -> bool:
    """Return True if e is a failed Left value."""
    return isinstance(e, Left)
