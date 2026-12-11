# Copyright 2025 Polyquantique

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#    http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Permutation matrices Python interface

References
----------
    [1] Collins, B., & Nagatsu, M. (2025). Weingarten calculus for centered random permutation
    matrices. arXiv preprint arXiv:2503.18453.

    [2] Cardin, Y., Collins, B., & Nagatsu, M. (2026). Moments of centered monomials in random
    permutation matrices. arXiv preprint arxiv:2612.13224.
"""

from math import factorial, prod
from functools import lru_cache
from itertools import product
from collections.abc import Sequence
from fractions import Fraction
from sympy import Expr, Symbol
from haarpy import set_partitions, meet_operation, partial_order, powerset
from ._utils import _simplify
from .partition import _coarsed_partition, _restricted_partition, _sequence_to_partition


@lru_cache
def mobius_function(
    partition_1: tuple[tuple[int, ...], ...], partition_2: tuple[tuple[int, ...], ...]
) -> int:
    """Returns the Möbius function of two given partitions (see [1])

    Parameters
    ----------
    partition_1 : tuple[tuple[int]
        The intersected partition

    partition_2 : tuple[tuple[int]]
        The partition summed over

    Raises
    ------
    ValueError
        If ``partition_1`` and ``partition_2`` are not partitions of the same underlying set

    Returns
    -------
    int
        The value of the Möbius function

    Examples
    --------
    >>> from haarpy import mobius_function
    >>> partition_1 = ((0, 3), (1, 2), (4,), (5,))
    >>> partition_2 = ((0, 1, 2), (3, 4, 5))
    >>> mobius_function(partition_1, partition_2)
    -2
    """
    partition_set_1 = tuple(set(block) for block in partition_1)
    partition_set_2 = tuple(set(block) for block in partition_2)

    if set().union(*partition_set_1) != set().union(*partition_set_2):
        raise ValueError(
            "partition_1 and partition_2 must be partitions of the same underlying set."
        )

    partition_intersection = tuple(
        sum(1 for block_1 in partition_set_1 if block_1 & block_2) for block_2 in partition_set_2
    )

    return prod(
        (-1) ** (block_count - 1) * factorial(block_count - 1)
        for block_count in partition_intersection
    )


@lru_cache
def weingarten_permutation(
    first_partition: tuple[tuple[int, ...], ...],
    second_partition: tuple[tuple[int, ...], ...],
    dimension: Symbol,
) -> Expr:
    r"""Returns the Weingarten function for random permutation matrices (see [1] Eq. (2.3))

    Parameters
    ----------
    first_partition : tuple[tuple[int, ...], ...]
        A partition of the set of :math:`k` integers :math:`[k] = \{1,2,\dots, k\}`

    second_partition : tuple[tuple[int, ...], ...]
        A second partition of the same set

    dimension : Symbol
        The dimension of the random permutation matrices

    Returns
    -------
    Expr
        The Weingarten function

    Example
    -------
    >>> from sympy import Symbol
    >>> from haarpy import weingarten_permutation
    >>> d = Symbol('d')
    >>> partition_1 = ((0, 1, 2), (3,))
    >>> partition_2 = ((0,), (1, 2, 3))
    >>> weingarten_permutation(partition_1, partition_2, 4)
    Fraction(5, 24)
    >>> weingarten_permutation(partition_1, partition_2, d)
    (d + 1)/(d*(d - 3)*(d - 2)*(d - 1))

    See Also
    --------
    :func:`haarpy.partition.meet_operation`
        Returns the greatest lower bound of the two input partitions
    :func:`haarpy.permutation.mobius_function`
        Returns the Möbius function of two given partitions
    """
    disjoint_partition_tuple = tuple(
        (partition for partition in set_partitions(block))
        for block in meet_operation(first_partition, second_partition)
    )

    inferieur_partition_tuple = (
        tuple(block for partition in partition_tuple for block in partition)
        for partition_tuple in product(*disjoint_partition_tuple)
    )

    if isinstance(dimension, int):
        weingarten = sum(
            Fraction(
                mobius_function(partition, first_partition)
                * mobius_function(partition, second_partition),
                prod(dimension - i for i, _ in enumerate(partition)),
            )
            for partition in inferieur_partition_tuple
        )
    else:
        weingarten_gen = (
            mobius_function(partition, first_partition)
            * mobius_function(partition, second_partition)
            / prod(dimension - i for i, _ in enumerate(partition))
            for partition in inferieur_partition_tuple
        )
        weingarten = _simplify(weingarten_gen)

    return weingarten


@lru_cache
def weingarten_centered_permutation(
    centering_partition: tuple[tuple[int, ...], ...],
    partition_1: tuple[tuple[int, ...], ...],
    partition_2: tuple[tuple[int, ...], ...],
    dimension: Symbol | int,
) -> Expr | Fraction:
    r"""Returns the Weingarten function for centered random permutation matrices (see [2] Eq. (3))

    Parameters
    ----------
    centering_partition: tuple[tuple[int, ...], ...]
        The centering partition

    partition_1 : tuple[tuple[int, ...], ...]
        A partition of the set of :math:`k` integers :math:`[k] = \{1,2,\dots, k\}`

    partition_2 : tuple[tuple[int, ...], ...]
        A second partition of the same set

    dimension : Symbol
        The dimension of the random permutation matrices

    Raises
    ------
    ValueError
        If the input partitions are incompatible

    Returns
    -------
    Expr
        The Weingarten function

    Example
    -------
    >>> from sympy import Symbol
    >>> from haarpy import weingarten_centered_permutation
    >>> d = Symbol('d')
    >>> centering = ((0,1), (2,), (3,4), (5,))
    >>> partition_1 = ((0,1,2), (3,4,5))
    >>> partition_2 = ((0,1), (2,), (3,4), (5,))
    >>> weingarten_centered_permutation(centering, partition_1, partition_2, d)
    1/(d*(d - 5)*(d - 3)*(d - 2))

    See Also
    --------
    :func:`haarpy.partition.meet_operation`
        Returns the greatest lower bound of the two input partitions
    :func:`haarpy.permutation.mobius_function`
        Returns the Möbius function of two given partitions
    """
    if not (
        sum(map(len, centering_partition))
        == sum(map(len, partition_1))
        == sum(map(len, partition_2))
    ):
        raise ValueError

    centering_length = len(centering_partition)
    weingarten = 0
    for subset in powerset(centering_length):
        coarsed = _coarsed_partition(centering_partition, subset)

        if not (partial_order(partition_1, coarsed) and partial_order(partition_2, coarsed)):
            continue

        weingarten += (-1) ** (centering_length - len(subset)) * prod(
            weingarten_permutation(
                _restricted_partition(partition_1, block),
                _restricted_partition(partition_2, block),
                dimension,
            )
            for block in coarsed
        )

    return weingarten if isinstance(dimension, int) else _simplify(weingarten)


@lru_cache
def haar_integral_permutation(
    row_indices: tuple[int, ...],
    column_indices: tuple[int, ...],
    dimension: Symbol,
) -> Expr:
    """Returns the integral over Haar random permutation matrices

    Parameters
    ----------
    row_indices : tuple[int, ...]
        A sequence of row indices

    column_indices : tuple[int, ...]
        A sequence of column indices

    Returns
    -------
    Expr
        The integral under the Haar measure

    Raises
    ------
    TypeError
        If the input parameters are not of type ``Sequence``
    ValueError
        If the input sequences are of different length

    Examples
    --------
    >>> from sympy import Symbol
    >>> from haarpy import haar_integral_permutation
    >>> d = Symbol('d')
    >>> row_indices = (0, 1, 2, 2)
    >>> column_indices = (1, 0, 2, 2)
    >>> haar_integral_permutation(row_indices, column_indices, 3)
    Fraction(1, 6)
    >>> haar_integral_permutation(row_indices, column_indices, d)
    1/(d*(d - 2)*(d - 1))

    See Also
    --------
    :func:`haarpy.permutation.weingarten_permutation`
        Returns the Weingarten function for random permutation matrices
    """
    if not (isinstance(row_indices, Sequence) and isinstance(column_indices, Sequence)):
        raise TypeError

    if len(row_indices) != len(column_indices):
        raise ValueError("Wrong tuple format")

    def sequence_to_partition(sequence: tuple) -> tuple[tuple[int]]:
        return sorted(
            sorted(index for index, value in enumerate(sequence) if value == unique)
            for unique in set(sequence)
        )

    row_partition = sequence_to_partition(row_indices)
    column_partition = sequence_to_partition(column_indices)

    return (
        Fraction(1, prod(dimension - i for i, _ in enumerate(row_partition)))
        if row_partition == column_partition and isinstance(dimension, int)
        else (
            1 / prod(dimension - i for i, _ in enumerate(row_partition))
            if row_partition == column_partition
            else 0
        )
    )


@lru_cache
def haar_integral_centered_permutation(
    centering_partition: tuple[tuple[int, ...], ...],
    row_indices: tuple[int, ...],
    column_indices: tuple[int, ...],
    dimension: Symbol | int,
) -> Expr | Fraction:
    """Returns the integral over centered monomials of Haar random permutation
    matrices (see [2] Eq. (5))

    Parameters
    ----------
    centering_partition: tuple[tuple[int, ...], ...]
        The centering partition

    row_indices : tuple[int, ...]
        A sequence of row indices

    column_indices : tuple[int, ...]
        A sequence of column indices

    dimension: Symbol | int
        The dimension of the permutation group

    Returns
    -------
    Expr
        The integral under the Haar measure

    Raises
    ------
    TypeError
        If the input parameters are not of type ``Sequence``
    TypeError
        If the dimension is neither a symbol nor a integer
    ValueError
        If the input sequences are of different length

    Examples
    --------
    >>> from sympy import Symbol
    >>> from haarpy import haar_integral_centered_permutation
    >>> d = Symbol('d')
    >>> centering = ((0,1), (2,3))
    >>> row_indices = (0,1,2,3)
    >>> column_indices = (1,0,3,2)
    >>> haar_integral_centered_permutation(centering, row_indices, column_indices, d)
    2*(2*d - 3)/(d**2*(d - 3)*(d - 2)*(d - 1)**2)

    See Also
    --------
    :func:`haarpy.partition.partial_order`
        Compares two partitions in terms of partial order
    :func:`haarpy.permutation.weingarten_centered_permutation`
        Returns the Weingarten function for centered random permutation matrices
    """
    if not (isinstance(row_indices, Sequence) and isinstance(column_indices, Sequence)):
        raise TypeError
    if not isinstance(dimension, (Expr, int)):
        raise TypeError
    if not sum(map(len, centering_partition)) == len(row_indices) == len(column_indices):
        raise ValueError

    size = len(row_indices)
    row_partition = _sequence_to_partition(row_indices)
    column_partition = _sequence_to_partition(column_indices)

    integral_gen = (
        weingarten_centered_permutation(
            centering_partition,
            partition_1,
            partition_2,
            dimension,
        )
        for partition_1, partition_2 in product(
            set_partitions(tuple(range(size))),
            repeat=2,
        )
        if partial_order(partition_1, row_partition)
        and partial_order(partition_2, column_partition)
    )

    return sum(integral_gen) if isinstance(dimension, int) else _simplify(integral_gen)
