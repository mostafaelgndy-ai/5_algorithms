"""Gauss-Jacobi method for solving a system of linear equations."""
"""Gauss-Jacobi: iterate x_i^(k+1) = (b_i - sum_{j != i} A[i][j] * x_j^(k)) / A[i][i]"""

from shared.common import SolverError
from shared.matrix import split_system


def gauss_jacobi(matrix, tol, max_iter):
    # Split the augmented matrix into A (coefficients) and b (right-hand side)
    A, b = split_system(matrix)
    n = len(A)  # number of unknowns

    # Step 1: the method divides by the diagonal, so it must not be zero
    for i in range(n):
        if abs(A[i][i]) < 1e-300:
            raise SolverError(
                "A zero element on the diagonal, Gauss-Jacobi cannot solve this system"
            )

    # Step 2: start by guessing that every unknown is 0
    x = [0.0] * n
    steps = []  # we save every iteration here (for the table)

    # Step 3: repeat the improvement up to max_iter times
    for it in range(1, max_iter + 1):

        # new values are stored in a separate list,
        # because Jacobi only uses OLD values during one iteration
        x_new = [0.0] * n

        for i in range(n):
            # add up (coefficient * old value) for all the other unknowns
            total = 0.0
            for j in range(n):
                if j != i:
                    total = total + A[i][j] * x[j]

            # new value = (b - the others) / diagonal
            x_new[i] = (b[i] - total) / A[i][i]

        # error = the biggest change among all unknowns
        err = 0.0
        for i in range(n):
            change = abs(x_new[i] - x[i])
            if change > err:
                err = change

        # the new values become the old values for the next iteration
        x = x_new

        # save this iteration as one row of the table
        entry = {"i": it}
        for k in range(n):
            entry["v" + str(k)] = round(x[k], 8)                    # type: ignore
        entry["error"] = err                                        # type: ignore
        steps.append(entry)

        # Step 4: if the change is small enough, we are done
        if err < tol:
            return {"solution": x, "steps": steps, "iterations": it}

    # If we reach this line, we never got accurate enough
    raise SolverError("Tolerance was not reached within the maximum number of iterations")