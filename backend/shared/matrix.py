"""Helpers for linear systems Ax = b passed as an augmented matrix."""

from __future__ import annotations

from .common import SolverError

# An augmented matrix is the coefficients with the right-hand side added as
# the last column. For example, the system:
#     4x + y = 9
#     x + 3y = 7
# is written as:
#     [[4, 1, 9],
#      [1, 3, 7]]


def parse_system(system: list[list[float]]) -> list[list[float]]:
    """Validate the augmented matrix; each row must have n coefficients + 1 RHS."""

    # Number of rows = number of equations = number of unknowns (n)
    rows = len(system)

    # An empty system has nothing to solve
    if rows == 0:
        raise SolverError("The system is empty")

    # Check every row: it must have n coefficients + 1 right-hand-side value,
    # so its length must be rows + 1.
    # Example: 2 equations -> each row needs 3 numbers.
    for row in system:
        if len(row) != rows + 1:
            raise SolverError(
                "Each system row needs n coefficients plus 1 right-hand-side value "
                "(an n x (n+1) augmented matrix)"
            )

    # Return a copy of the matrix. row[:] makes a new list for each row,
    # so changing the result later will not change the original input.
    return [row[:] for row in system]


def split_system(matrix: list[list[float]]) -> tuple[list[list[float]], list[float]]:
    """Split an augmented matrix into the coefficient matrix A and the right-hand side b."""

    # n = number of unknowns (the number of rows)
    n = len(matrix)

    # Return two things:
    #   1) A: from each row, take the first n numbers (the coefficients)
    #   2) b: from each row, take the number at position n (the last column)
    #
    # Example: [[4, 1, 9], [1, 3, 7]]
    #   A = [[4, 1], [1, 3]]
    #   b = [9, 7]
    return [row[:n] for row in matrix], [row[n] for row in matrix]