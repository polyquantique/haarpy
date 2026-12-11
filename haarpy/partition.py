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
Partition Python interface

References
----------
    [1] Collins, B., & Nagatsu, M. (2025). Weingarten calculus for centered random permutation
    matrices. arXiv preprint arXiv:2503.18453.

    [2] Cardin, Y., Collins, B., & Nagatsu, M. (2026). Moments of centered monomials in random
    permutation matrices. arXiv preprint arxiv:2612.13224.

    [3] Matsumoto, S. (2013). Weingarten calculus for matrix ensembles associated with compact
    symmetric spaces. arXiv preprint arXiv:1301.5401.

    [4] Nica, A., & Speicher, R. (2006). Lectures on the combinatorics of free probability
    (Vol. 13). Cambridge University Press.
"""

from functools import lru_cache
from collections.abc import Iterator
from itertools import product, chain, combinations
from sympy import Symbol, Matrix, Expr


def set_partitions(collection: tuple) -> Iterator[tuple[tuple, ...]]:
    """Returns the partitionning of a given collection (set) of objects
    into non-empty subsets

    Parameters
    ----------
    collection :tuple
        An indexable iterable to be partitionned

    Returns
    -------
    Iterator : tuple[tuple]
        All partitions of the input collection

    Raises
    ------
    TypeError
        If the collection is not a tuple

    Examples
    --------
    >>> from haarpy import set_partitions
    >>> for partition in set_partitions((0,1,2)):
    >>>     print(partition)
    ((0, 1, 2),)
    ((0,), (1, 2))
    ((0, 1), (2,))
    ((0, 2), (1,))
    ((0,), (1,), (2,))
    """
    if not isinstance(collection, tuple):
        raise TypeError("collection must be a tuple")

    if len(collection) in (0, 1):
        yield (collection,)
        return

    first = collection[0]
    for smaller in set_partitions(collection[1:]):
        for index, subset in enumerate(smaller):
            yield ((first,) + subset,) + smaller[:index] + smaller[index + 1 :]
        yield ((first,),) + smaller


def pair_partitions(
    seed: tuple[int, ...],
) -> Iterator[tuple[tuple[int, ...], ...]]:
    """Returns the pair partitions of a given set

    Parameters
    ----------
    seed : tuple[int]
        A tuple representing the (multi-)set that will be partitioned.

    Returns
    -------
    Iterator[tuple[tuple[int]]]
        All the single-double partitions of the tuple

    Raises
    ------
    TypeError
        If the seed is not a tuple

    Examples
    --------
    >>> from haarpy import pair_partitions
    >>> for matching in pair_partitions((0,1,2,3)):
    >>>     print(matching)
    ((0, 1), (2, 3))
    ((0, 2), (1, 3))
    ((0, 3), (1, 2))
    """
    if not isinstance(seed, tuple):
        raise TypeError("seed must be a tuple")

    if len(seed) in (0, 2):
        yield (seed,)
        return

    for idx1 in range(1, len(seed)):
        item_partition = (seed[0], seed[idx1])
        rest = seed[1:idx1] + seed[idx1 + 1 :]
        rest_partitions = pair_partitions(rest)
        for p in rest_partitions:
            yield ((item_partition),) + p


def powerset(k: int) -> Iterator[tuple[int, ...]]:
    r"""returns the powerset of the sequence :math:`\{0,1,...,k-1\}`

    Parameters
    ----------
    k : int
        The size of the set :math:`[k] = \{0,1,\dots, k-1\}`

    Raises
    ------
    TypeError
        If ``k`` is not a nonnegative integer

    Returns
    -------
    Iterator[tuple[int, ...]]
        The subsets of :math:`\{0,1,...,k-1\}`

    Examples
    --------
    >>> from haarpy import powerset
    >>> print(list(powerset(3)))
    [(), (0,), (1,), (2,), (0, 1), (0, 2), (1, 2), (0, 1, 2)]

    """
    if not isinstance(k, int) or k < 0:
        raise TypeError

    seq = range(k)
    return chain.from_iterable(combinations(seq, val) for val in range(k + 1))


@lru_cache
def _coarsed_partition(
    partition: tuple[tuple[int, ...], ...],
    subset: tuple[int, ...],
) -> tuple[tuple[int, ...], ...]:
    r"""Returns :math:`\pi_{M}`, the partition obtained from the math:`T` blocks partition
    math:`\pi` by merging all blocks math:`B_t` with math:`t\in M\subseteq [T]` into
    one block and leaving the other blocks unchanged

    Parameters
    ----------
    partition : tuple[tuple[int, ...], ...]
        The partition :math:`\pi` with math:`T` blocks

    subset : tuple[int, ...]
        A subset of :math:`[T]`

    Returns
    -------
    tuple[tuple[int, ...], ...]
        The coarsed partition
    """
    if len(subset) <= 1:
        return partition

    rest_partition = (tuple(sorted(element for block in subset for element in partition[block])),)
    fix_partition = tuple(
        partition[block] for block in range(len(partition)) if block not in subset
    )
    return tuple(
        sorted(
            rest_partition + fix_partition,
            key=lambda x: x[0],
        )
    )


@lru_cache
def _restricted_partition(
    partition: tuple[tuple[int, ...], ...],
    subset: tuple[int, ...],
) -> tuple[tuple[int, ...], ...]:
    r"""Returns :math:`\pi\big|_{A}`, the restriction of partition :math:`\pi\in\mathcal{P}(k)`
    to the set :math:`A\subseteq [k]`

    Parameters
    ----------
    partition : tuple[tuple[int, ...], ...]
        The partition :math:`\pi\in\mathcal{P}(k)`

    subset : tuple[int, ...]
        A subset :math:`A\subseteq [k]`

    Returns
    -------
    tuple[tuple[int, ...], ...]
        The partition restricted to the input set :math:`A\subseteq [k]`

    Notes
    -----
    The elements of the output partition are reindexed so that it partitions the set
    :math:`\pi\in\mathcal{P}(\ell)` for a given interger :math:`|A| = \ell \leq k`
    """
    if not subset:
        return ((),)
    subset_idx = {value: index for index, value in enumerate(subset)}
    comprehension = tuple(tuple(subset_idx[i] for i in block if i in subset) for block in partition)
    return tuple(
        sorted(
            (block for block in comprehension if block),
            key=lambda x: x[0],
        )
    )


@lru_cache
def _sequence_to_partition(
    sequence: tuple[int, ...],
) -> tuple[tuple[int, ...], ...]:
    r"""Returns the partition :math:`\Pi_{\mathbf{i}}\in\mathcal{P}(k)` associated
    to a sequence :math:`\mathbf{i} = (i_1,\dots, i_k)`

    Parameters
    ----------
    sequence : tuple[int, ...]
        A sequence :math:`\mathbf{i} = (i_1,\dots, i_k)`

    Returns
    -------
    tuple[tuple[int, ...], ...]
        The associated partition :math:`\Pi_{\mathbf{i}}\in\mathcal{P}(k)`
    """
    return (
        tuple(
            sorted(
                tuple(sorted(index for index, value in enumerate(sequence) if value == unique))
                for unique in set(sequence)
            )
        )
        if sequence
        else ((),)
    )


@lru_cache
def partial_order(
    partition_1: tuple[tuple[int, ...], ...], partition_2: tuple[tuple[int, ...], ...]
) -> bool:
    """Checks if ``parition_1 <= partition_2`` in terms of partial order

    Parameters
    ----------
    partition_1 : tuple[tuple[int]]
        The partition of lower order

    partition_2 : tuple[tuple[int]]
        The partition of higher order

    Returns
    -------
    bool
        ``True`` if ``partition_1 <= partition_2``

    Notes
    -----
    For ``parition_1`` and ``partition_2``, two partitions of the same set, we call
    ``partition_1 <= partition_2`` if and only if each block of ``partition_1`` is
    contained in some block of ``partition_2``

    Examples
    --------
    >>> from haarpy import partial_order
    >>> partition_1 = ((0, 1), (2, 3), (4,))
    >>> partition_2 = ((0, 1), (2, 3, 4))
    >>> partition_3 = ((0, 4), (1, 2, 3))
    >>> partial_order(partition_1, partition_2)
    True
    >>> partial_order(partition_1, partition_3)
    False
    """
    for part in partition_1:
        if all(not set(part).issubset(bigger_part) for bigger_part in partition_2):
            return False

    return True


@lru_cache
def meet_operation(
    partition_1: tuple[tuple[int, ...], ...], partition_2: tuple[tuple[int, ...], ...]
) -> tuple[tuple[int, ...], ...]:
    """Returns the greatest lower bound of the two input partitions

    Parameters
    ----------
    partition_1 : tuple[tuple[int]]
        The partition of a set

    partition_2 : tuple[tuple[int]]
        A second partition of the same set

    Returns
    -------
    tuple[tuple]
        The greatest lower bound

    Notes
    -----
    For ``parition_1`` and ``partition_2``, two partitions of the same set,
    the meet operation yields the greatest lower bound of both partitions

    The meet operation symbol is ``∧``, for instance
    ``((0, 1), (2, 3), (4,)) ∧ ((0, 1, 2), (3, 4)) = ((0, 1), (2,), (3,), (4,))``

    Examples
    --------
    >>> from haarpy import meet_operation
    >>> partition_1 = ((0, 1), (2, 3), (4,))
    >>> partition_2 = ((0, 1, 2), (3, 4))
    >>> meet_operation(partition_1, partition_2)
    ((0, 1), (2,), (3,), (4,))
    """
    partition_1 = tuple(set(part) for part in partition_1)
    partition_2 = tuple(set(part) for part in partition_2)

    meet_list = [
        block_1 & block_2
        for block_1, block_2 in product(partition_1, partition_2)
        if block_1 & block_2
    ]

    return tuple(sorted(tuple(sorted(block)) for block in meet_list))


@lru_cache
def join_operation(
    partition_1: tuple[tuple[int, ...], ...], partition_2: tuple[tuple[int, ...], ...]
) -> tuple[tuple[int, ...], ...]:
    """Returns the least upper bound of the two input partitions

    Parameters
    ----------
    partition_1 : tuple[tuple[int]]
        The partition of a set

    partition_2 : tuple[tuple[int]]
        A second partition of the same set

    Returns
    ------
    tuple[tuple[int]]
        The least upper bound

    Notes
    -----
    For ``parition_1`` and ``partition_2``, two partitions of the same set,
    the join operation yields the least upper bound of both partitions

    The join operation symbol is ``∨``, for instance
    ``((0, 1), (2,), (3, 4)) ∨ ((0, 2), (1,), (3,), (4,)) = ((0, 1, 2), (3, 4))``

    Examples
    --------
    >>> from haarpy import join_operation
    >>> partition_1 = ((0, 1), (2,), (3, 4))
    >>> partition_2 = ((0, 2), (1,), (3,), (4,))
    >>> join_operation(partition_1, partition_2)
    ((0, 1, 2), (3, 4))
    """
    parent = [
        {index for value in block1 for index, block2 in enumerate(partition_2) if value in block2}
        for block1 in partition_1
    ]

    merged = []
    for index_set in parent:
        overlap = [m for m in merged if m & index_set]
        for m in overlap:
            index_set |= m
            merged.remove(m)
        merged.append(index_set)

    return tuple(
        sorted(
            tuple(sorted(value for index in block for value in partition_2[index]))
            for block in merged
        )
    )


def non_crossing_partitions(n: int, pair: bool = False) -> Iterator[tuple[tuple[int, ...], ...]]:
    r"""Yields non crossing partitions of the set :math:`[n] = \{1,2,...,n\}`

    Parameters
    ----------
    n : int
        The size of the partitioned set :math:`[n]`

    pair : bool
        ``True`` to yield only pair partitions

    Returns
    -------
    Iterator[tuple[tuple[int, ...], ...]]
        Yields the non-crossing partitions

    Raises
    ------
    TypeError
        If parameter ``n`` is not of type ``int``
    ValueError
        If ``n < 0`` or if pair is ``True`` and ``n`` is odd

    Examples
    --------
    >>> from haarpy import non_crossing_partitions
    >>> for partition in non_crossing_partitions(3):
    >>>     print(partition)
    ((0,), (1,), (2,))
    ((0,), (1, 2))
    ((0, 2), (1,))
    ((0, 1), (2,))
    ((0, 1, 2),)
    >>> for partition in non_crossing_partitions(6, pair = True):
    >>>     print(partition)
    ((0, 5), (1, 4), (2, 3))
    ((0, 5), (1, 2), (3, 4))
    ((0, 3), (1, 2), (4, 5))
    ((0, 1), (2, 5), (3, 4))
    ((0, 1), (2, 3), (4, 5))
    """
    if not isinstance(n, int):
        raise TypeError
    if n < 0 or (pair and n % 2):
        raise ValueError

    def recursion_partitions(elements, active_partitions, inactive_partitions, pair):
        if not elements:
            if not pair or all(
                len(block) == 2 for block in active_partitions + inactive_partitions
            ):
                yield active_partitions + inactive_partitions
            return

        element = elements.pop()

        # pair partitions pruning
        if pair:
            open_blocks = sum(1 for b in active_partitions if len(b) == 1)
            if open_blocks > len(elements) + 1:
                elements.append(element)
                return

        active_partitions.append([element])
        yield from recursion_partitions(elements, active_partitions, inactive_partitions, pair)
        active_partitions.pop()

        size = len(active_partitions)
        for block in active_partitions[::-1]:
            if not pair or len(block) < 2:
                block.append(element)
                yield from recursion_partitions(
                    elements, active_partitions, inactive_partitions, pair
                )
                block.pop()

            # remove potential crossing
            inactive_partitions.append(active_partitions.pop())

        for _ in range(size):
            active_partitions.append(inactive_partitions.pop())

        elements.append(element)

    for partition in recursion_partitions(list(range(n - 1, -1, -1)), [], [], pair):
        yield tuple(sorted(map(tuple, partition), key=lambda x: x[0]))


@lru_cache
def is_crossing_partition(partition: tuple[tuple[int, ...], ...]) -> bool:
    """Checks if a given partition is crossing

    Parameters
    ----------
    partition : tuple[tuple[int, ...], ...]
        The partition of a set

    Returns
    -------
    bool
        ``True`` if the partition is crossing, ``False`` otherwise

    Examples
    --------
    >>> from haarpy import is_crossing_partition
    >>> is_crossing_partition(((0,2,4), (1,3)))
    True
    >>> is_crossing_partition(((0,3,4), (1,2)))
    False
    """
    filtered_partition = tuple(
        block for block in partition if len(block) != 1 and block[0] + 1 != block[-1]
    )

    for index, previous_block in enumerate(filtered_partition[:-1]):
        for next_block in filtered_partition[index + 1 :]:
            if previous_block[-1] < next_block[0]:
                break
            for value in previous_block[1:]:
                if next_block[0] < value < next_block[-1]:
                    return True

    return False


@lru_cache
def gram_matrix(
    partition_tuple: tuple[tuple[tuple[int, ...], ...], ...],
    group_dimension: Symbol,
) -> Matrix:
    """Generates the Gram matrix of a given input set of partitions

    Parameters
    ----------
    partition_tuple : tuple[tuple[tuple[int, ...], ...], ...]
        A set of partitions

    group_dimension : Symbol
        The dimension of the underlying group

    Returns
    -------
    Matrix
        The symbolic Gram matrix

    Raises
    ------
    TypeError
        If the parameter ``group_dimension`` is neither a symbol or an integer

    Examples
    --------
    >>> from haarpy import gram_matrix
    >>> from sympy import Symbol
    >>> n = Symbol('n')
    >>> pair_partition_tuple = (((0, 1), (2, 3)), ((0, 3), (1, 2)))
    >>> gram_matrix(pair_partition_tuple, n)
    Matrix([
    [n**2,    n],
    [   n, n**2]])
    """
    if not isinstance(group_dimension, (Expr, int)):
        raise TypeError

    return Matrix(
        tuple(
            tuple(
                group_dimension ** len(join_operation(partition_row, partition_col))
                for partition_col in partition_tuple
            )
            for partition_row in partition_tuple
        )
    )
