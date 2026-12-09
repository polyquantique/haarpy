# Copyright 2026 Polyquantique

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
Utility Python interface
"""

from math import factorial, prod
from itertools import product, combinations
from collections import Counter
from collections.abc import Iterable
from fractions import Fraction
from sympy import Add, Mul, together, fraction, factor, factor_list, Expr, PolificationFailed


def _simplify(expr_iter: Expr | Iterable[Expr], constant: Fraction = Fraction(1, 1)) -> Expr:
    """Factorizes a sum of rational fractions into a
    single factorized, simplified fraction

    Parameters
    ----------
    expr_iter : Expr | Itearable[Expr]
        The expression to be simplified

    constant : Fraction
        A constant fraction multiplying the simplification result

    Returns
    -------
    Expr
        The simplified fraction
    """
    equation = together(expr_iter if isinstance(expr_iter, Expr) else Add(*expr_iter))
    # automatically factorises the denominator
    num, denum = fraction(constant * equation)

    # Error occurs if numerator is a constant
    try:
        num_factor_list = factor_list(num)
    except PolificationFailed:
        return factor(num) / denum

    denum_factor_list = factor_list(denum)

    # gets rid of common factors
    num_factor_dict, denum_factor_dict = dict(num_factor_list[1]), dict(denum_factor_list[1])
    for fact in num_factor_dict:
        if fact in denum_factor_dict:
            common = min(num_factor_dict[fact], denum_factor_dict[fact])
            num_factor_dict[fact] -= common
            denum_factor_dict[fact] -= common

    num_simplified = Mul(*(fact**power for fact, power in num_factor_dict.items()))
    denum_simplified = Mul(*(fact**power for fact, power in denum_factor_dict.items()))
    constant_simplified = Fraction(num_factor_list[0], denum_factor_list[0])

    return Mul(constant_simplified.numerator, num_simplified, evaluate=False) / Mul(
        constant_simplified.denominator, denum_simplified, evaluate=False
    )


def _generate_matrices_with_row_sums(
    row_sums: tuple[int, ...],
    col_count: int,
) -> Iterable[tuple[tuple[int, ...], ...]]:
    """Yields all nonnegative integer matrices with prescribed row sums

    Parameters
    ----------
    row_sums : tuple[int, ...]
        Sum of each row

    col_count : int
        The number of columns

    Returns
    -------
    iterator of tuple[tuple[int, ...], ...]
        Yields all nonnegative integer matrix with prescribed row sum
    """

    def generate_compositions(total: int, length: int) -> Iterable[tuple[int, ...]]:
        "Generate all fixed length tuples of nonnegative integers summing to total"
        if length == 1:
            yield (total,)
            return

        for first in range(total + 1):
            for rest in generate_compositions(total - first, length - 1):
                yield (first,) + rest

    row_options = [list(generate_compositions(r, col_count)) for r in row_sums]
    for rows in product(*row_options):
        yield tuple(rows)


def _vector_multinomial(
    row_sums: tuple[int, ...], power_matrix: tuple[tuple[int, ...], ...]
) -> int:
    """Product of multinomial coefficients

    Parameters
    ----------
    row_sums : tuple[int, ...]
        Sum of each row

    power_matrix : tuple[tuple[int, ...], ...]
        Power matrix of non-negative integers

    Returns
    -------
    int
        the product of the multinomial coefficients
    """

    def multinomial(total: int, parts: tuple[int, ...]) -> int:
        """Multinomial coefficient total! / prod parts_i!"""
        if sum(parts) != total:
            return 0

        out = factorial(total)
        for p in parts:
            out //= factorial(p)
        return out

    return prod(multinomial(s, row) for s, row in zip(row_sums, power_matrix))


def _is_power_matrix(power_matrix: tuple[tuple[int, ...], ...] | list[list[int]]) -> bool:
    """Return true if the input is a proper power matrix

    Parameters
    ----------
    power_matrix : tuple[tuple[int, ...], ...] | list[list[int]]
        a power matrix

    Returns
    -------
    bool
        `True` if proper power matrix
    """
    if not isinstance(power_matrix, (tuple, list)):
        return False

    if not all(isinstance(row, (tuple, list)) for row in power_matrix):
        return False

    if not all(
        isinstance(element, int) and element >= 0 for row in power_matrix for element in row
    ):
        return False

    return True


def _matrix_to_sequence(
    power_matrix: tuple[tuple[int, ...], ...],
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Converts power matrix to sequences of row and column indices

    Parameters
    ----------
    power_matrix : tuple[tuple[int, ...], ...] | list[list[int]]
        a power matrix

    Returns
    -------
    tuple[tuple[int, ...], tuple[int, ...]]
        the associated row and column sequences
    """
    row_index = tuple(
        i for i, j in enumerate(sum(k for k in row) for row in power_matrix) for _ in range(j)
    )
    col_index = tuple(
        i
        for row in power_matrix
        for i, j in zip(tuple(range(len(power_matrix[0]))), row)
        for _ in range(j)
    )

    return row_index, col_index


def _sequence_to_matrix(
    row_index_tuple: tuple[tuple[int, ...], ...],
    col_index_tuple: tuple[tuple[int, ...], ...],
) -> list[tuple[tuple[int, ...], ...]]:
    """Converts sequences of row and column indices to a power matrix.
        Will generate as many matrices as there are inputs

    Parameters
    ----------
    row_index_tuple: tuple[tuple[int, ...], ...]
        a tuple of tuples of row indices

    col_index_tuple: tuple[tuple[int, ...], ...]
        a tuple of tuples of column indices

    Returns
    -------
    list[tuple[tuple[int, ...], tuple[int, ...]]]
        a list of power matrices
    """
    if len(row_index_tuple) != len(col_index_tuple):
        raise ValueError
    if not all(len(row) == len(col) for row, col in zip(row_index_tuple, col_index_tuple)):
        raise ValueError

    index_set = set(
        index for index_list in row_index_tuple + col_index_tuple for index in index_list
    )
    index_dict = {value: index for index, value in enumerate(index_set)}
    index_length = len(index_dict)
    matrix_list = [
        [[0] * index_length for _ in range(index_length)] for _ in range(len(row_index_tuple))
    ]
    for position, index_values in enumerate(zip(row_index_tuple, col_index_tuple)):
        for r, c in zip(*index_values):
            matrix_list[position][index_dict[r]][index_dict[c]] += 1

    return [tuple(tuple(row) for row in matrix) for matrix in matrix_list]


def _compressed_unitary_pair(
    matrix_tuple: tuple[tuple[tuple[int, ...], tuple[tuple[int, ...]]]],
) -> tuple[tuple[tuple[int, ...], tuple[tuple[int, ...]]]]:
    """Simplifies a pair of power matrices for Haar unitary integral

    Parameters
    ----------
    matrix_tuple: tuple[tuple[tuple[int, ...], tuple[tuple[int, ...]]]]
        two power matrices to be compressed

    Returns
    -------
    tuple[tuple[tuple[int, ...], tuple[tuple[int, ...]]]]
        the simpliest power matrices yielding the same Haar unitary integral
    """
    sequence_list = [_matrix_to_sequence(matrix) for matrix in matrix_tuple]
    row_sequence_list = [sequence[0] for sequence in sequence_list]
    col_sequence_list = [sequence[1] for sequence in sequence_list]

    def compression(sequence_list):
        index_set = set(index for index_tuple in sequence_list for index in index_tuple)
        index_dict = {value: index for index, value in enumerate(index_set)}
        compressed_sequence_tuple = tuple(
            tuple(index_dict[i] for i in index_tuple) for index_tuple in sequence_list
        )

        return len(index_set), compressed_sequence_tuple

    row_count, row_compressed_seq_tuple = compression(row_sequence_list)
    col_count, col_compressed_seq_tuple = compression(col_sequence_list)
    matrix_list = [[[0] * col_count for _ in range(row_count)] for _ in range(2)]

    for i in range(2):
        for r, c in zip(row_compressed_seq_tuple[i], col_compressed_seq_tuple[i]):
            matrix_list[i][r][c] += 1

    return [tuple(tuple(row) for row in matrix) for matrix in matrix_list]


def _expand_centered_monomials(
    partition: tuple[tuple[int, ...], ...],
) -> Counter:
    """Expands an average of centered monomials into individual monomials

    Given a partition representing a product of centered monomials, expands
    the corresponding average into a linear combination of uncentered
    monomials using inclusion-exclusion. Each monomial is represented by a
    partition, and the returned Counter maps each partition to its integer
    coefficient.

    This expansion is primarily intended for validating the centered-monomial
    algorithm against brute-force computations.

    Parameters
    ----------
    partition: tuple[tuple[int, ...], ...]
        A partition representing a product of centered monomials

    Returns:
    Counter
        A Counter mapping the partitions of individual monomials to their
        integer coefficients in the expansion
    """
    n = len(partition)
    expansion = Counter()

    for r in range(n + 1):
        for indices in combinations(range(n), r):
            selected = [partition[i] for i in indices]
            unselected = [
                partition[i]
                for i in range(n)
                if i not in indices
            ]

            if selected:
                selected = (tuple(x for m in selected for x in m),)
            else:
                selected = ()

            term = tuple(sorted(selected + tuple(unselected)))
            expansion[term] += (-1) ** (n - r)

    return expansion
