"""Backend API: the website sends a request to /api/solve and this file runs the chosen method."""

from __future__ import annotations

import math
from typing import Any, Literal, Optional

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from shared.common import SolverError
from shared.equation import InvalidEquation, make_function
from shared.matrix import parse_system
from functions.bisection import bisection
from functions.gauss_jacobi import gauss_jacobi
from functions.linear_regression import linear_regression
from functions.modified_secant import modified_secant
from functions.secant import secant

app = FastAPI(title="5_algorithms API")

# Allow the website (running on port 3000) to talk to this backend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def read_root():
    return {"message": "Welcome to the 5_algorithms backend"}


@app.get("/health")
def health():
    return {"status": "ok"}


# ---------------------------------------------------------------------------
# Shapes of the data coming in and going out
# (FastAPI checks the data automatically using these classes)
# ---------------------------------------------------------------------------

Method = Literal["bisection", "gauss_jacobi", "linear_regression", "secant", "modified_secant"]


class Params(BaseModel):
    a: Optional[float] = None
    b: Optional[float] = None
    x0: Optional[float] = None
    x1: Optional[float] = None
    delta: Optional[float] = None
    tolerance: float = Field(default=1e-4, gt=0)
    max_iterations: int = Field(default=50, ge=1, le=10000)


class SolveRequest(BaseModel):
    method: Method
    equation: Optional[str] = None
    system: Optional[list[list[float]]] = None
    data: Optional[list[list[float]]] = None
    params: Params


class GraphData(BaseModel):
    root: Optional[float] = None
    points: list[list[float]] = Field(default_factory=list)
    scatter: Optional[list[list[float]]] = None
    line: Optional[list[list[float]]] = None


class SolveResponse(BaseModel):
    method: Method
    equation: Optional[str] = None
    root: Optional[float] = None
    solution: Optional[list[float]] = None
    coefficients: Optional[list[float]] = None
    r2: Optional[float] = None
    n_points: Optional[int] = None
    iterations: int
    error: float
    converged: bool
    steps: list[dict[str, Any]]
    graph: Optional[GraphData] = None


# ---------------------------------------------------------------------------
# Helpers that prepare the graph for the website
# ---------------------------------------------------------------------------


def _graph_points(f, root, a, b):
    """Calculate 200 points of f(x) so the website can draw the curve."""
    # Choose the range of x values to draw
    if a is not None and b is not None and a < b:
        x_min = a
        x_max = b
    else:
        # no interval given: draw a window around the root
        span = max(abs(root) * 0.5, 2.0, 1e-2)
        x_min = root - span
        x_max = root + span

    n = 200
    points = []
    for i in range(n + 1):
        x = x_min + (x_max - x_min) * i / n
        try:
            y = f(x)
        except Exception:
            continue  # skip x values where f(x) cannot be calculated
        if not (math.isnan(y) or math.isinf(y)):
            points.append([round(x, 8), round(y, 8)])

    return GraphData(root=round(root, 8), points=points)


def _regression_graph(points, coefficients):
    """Prepare the dots (the data) and the fitted line y = a + b*x."""
    intercept = coefficients[0]
    slope = coefficients[1]

    # find the smallest and largest x
    xs = []
    for row in points:
        xs.append(float(row[0]))
    x_min = min(xs)
    x_max = max(xs)
    if x_min == x_max:  # all x equal, widen a little so a line can be drawn
        x_min = x_min - 1.0
        x_max = x_max + 1.0

    # the dots
    scatter = []
    for row in points:
        scatter.append([round(float(row[0]), 8), round(float(row[1]), 8)])

    # the line only needs two points: the left end and the right end
    line = [
        [round(x_min, 8), round(intercept + slope * x_min, 8)],
        [round(x_max, 8), round(intercept + slope * x_max, 8)],
    ]
    return GraphData(root=None, points=[], scatter=scatter, line=line)


# ---------------------------------------------------------------------------
# The main endpoint: POST /api/solve
# ---------------------------------------------------------------------------


@app.post("/api/solve", response_model=SolveResponse)
def solve(req: SolveRequest):
    p = req.params
    method = req.method
    numeric_methods = ("bisection", "secant", "modified_secant")

    # Step 1: prepare the input depending on the method
    if method == "linear_regression":
        if req.data is None:
            raise SolverError("Linear regression requires data points (x y on each row)")
        data = req.data

    elif method in numeric_methods:
        if not req.equation:
            raise SolverError("An equation f(x) is required for this method")
        try:
            f = make_function(req.equation)  # turn the text into a real function
        except InvalidEquation as exc:
            raise SolverError(f"Invalid equation: {exc}")

    else:  # gauss_jacobi
        if req.system is None:
            raise SolverError("This method requires the system matrix (n rows, each with n coefficients + 1 RHS)")
        system = parse_system(req.system)

    # Step 2: run the chosen method
    try:
        if method == "bisection":
            if p.a is None or p.b is None:
                raise SolverError("Bisection requires interval start (a) and end (b)")
            if p.a >= p.b:
                raise SolverError("Interval start a must be less than b")
            res = bisection(f, p.a, p.b, p.tolerance, p.max_iterations)             # pyright: ignore[reportPossiblyUnboundVariable]

        elif method == "secant":
            if p.x0 is None or p.x1 is None:
                raise SolverError("The secant requires first (x0) and second (x1) guesses")
            res = secant(f, p.x0, p.x1, p.tolerance, p.max_iterations)             # pyright: ignore[reportPossiblyUnboundVariable]

        elif method == "modified_secant":
            if p.x0 is None:
                raise SolverError("The modified secant requires an initial guess (x0)")
            res = modified_secant(f, p.x0, p.delta or 0.01, p.tolerance, p.max_iterations)          # pyright: ignore[reportPossiblyUnboundVariable]

        elif method == "gauss_jacobi":
            res = gauss_jacobi(system, p.tolerance, p.max_iterations) # pyright: ignore[reportPossiblyUnboundVariable]

        else:  # linear_regression
            res = linear_regression(data)               # pyright: ignore[reportPossiblyUnboundVariable]

    except OverflowError:
        raise SolverError("The calculation overflowed, check the inputs")

    # Step 3: prepare the graph (only some methods have one)
    if method in numeric_methods:
        graph = _graph_points(f, float(res["root"]), p.a, p.b)              # pyright: ignore[reportPossiblyUnboundVariable]
    elif method == "linear_regression":
        graph = _regression_graph(data, res["coefficients"])  # pyright: ignore[reportPossiblyUnboundVariable]
    else:
        graph = None  # gauss_jacobi has no graph

    # Step 4: find the final error value
    error = res.get("error")
    if error is None:
        # take it from the last step if there is one, otherwise use 0
        error = 0.0
        if len(res["steps"]) > 0 and "error" in res["steps"][-1]:
            error = float(res["steps"][-1]["error"])

    # Step 5: root only exists for some methods
    root = None
    if "root" in res:
        root = float(res["root"])

    # Step 6: send the answer back to the website
    return {
        "method": method,
        "equation": req.equation,
        "root": root,
        "solution": res.get("solution"),
        "coefficients": res.get("coefficients"),
        "r2": res.get("r2"),
        "n_points": res.get("n_points"),
        "iterations": int(res.get("iterations", 0)),
        "error": float(error),
        "converged": True,
        "steps": res["steps"],
        "graph": graph,
    }