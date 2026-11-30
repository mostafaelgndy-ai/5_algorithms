# 5_algorithms — Numerical Equation Solver

A Numerical Methods (Math 3) project: solve `f(x) = 0` with classical root-finding
algorithms, fit a least-squares line, and solve linear systems `Ax = b` with the
Gauss-Jacobi method. Includes a bonus web UI (Next.js) that talks to a Python
FastAPI backend.

## Features

- Enter any equation in `x` — powers with `^`, functions like `sin`, `cos`, `exp`, `log`.
  Unicode lookalikes (pasted minus signs, `x²`-style superscripts, `×`, `÷`) are normalized automatically.
- Pick a method from a dropdown; the required fields change with it.
- The Gauss-Jacobi method accepts a linear system typed as matrix rows in a text area.
- Linear regression accepts `(x, y)` data points typed one pair per line and
  returns the fitted line, slope, intercept and R².
- Client-side validation before the request is sent (interval order, positive
  tolerance, positive integer max iterations, square system, data pairs, etc.).
- Result card: approximate root / solution vector / regression coefficients,
  number of iterations or data points, final error or RMSE, method used.
- Collapsible steps table with one row per iteration or data point (columns
  depend on the method).
- An SVG plot of `f(x)` with the root marked, or a scatter plot with the fitted
  regression line.
- Backend error messages are surfaced in a red error box.
- Responsive layout (single column on mobile) with automatic dark mode.

## The five methods

| Display name             | Required fields                                | Value sent to the API |
| ------------------------ | ---------------------------------------------- | --------------------- |
| Bisection Method         | interval start `a`, end `b`                    | `bisection`           |
| Gauss-Jacobi Iteration   | system `Ax = b` + tolerance + max iterations   | `gauss_jacobi`        |
| Linear Regression        | data points `(x, y)`                           | `linear_regression`   |
| Secant Method            | first guess `x0`, second `x1`                  | `secant`              |
| Modified Secant Method   | initial guess `x0`, perturbation delta         | `modified_secant`     |


Convergence criteria: `|x_new − x_old| < tolerance` (or `|f(x)| < tolerance`)
within `max_iterations`; otherwise the backend answers with
`"Tolerance was not reached within the maximum number of iterations"`.
Linear regression is not iterative: it computes the least-squares fit directly
from the data points.

## Project structure

```
5_algorithms/
├── package.json          # root scripts: npm run start runs BOTH servers
├── README.md
├── .gitignore
├── backend/              # FastAPI (Python 3.13 venv in backend/.venv)
│   ├── main.py           # the FastAPI app + POST /api/solve dispatch
│   ├── functions/        # one file per function
│   │   ├── bisection.py
│   │   ├── secant.py
│   │   ├── modified_secant.py
│   │   ├── gauss_jacobi.py
│   │   ├── linear_regression.py
│   │   ├── equation.py   # safe f(x) parsing (AST, ^ as power)
│   │   ├── matrix.py     # augmented-matrix validation/split helpers
│   │   └── common.py     # SolverError + finite() check
│   ├── requirements.txt  # fastapi, uvicorn[standard]
│   └── .venv/            # gitignored virtual environment
└── frontend/             # Next.js 16 (App Router, TypeScript, Turbopack)
    ├── app/
    │   ├── layout.tsx    # Inter font, metadata, LTR
    │   ├── page.tsx      # the solver UI ("use client")
    │   ├── page.module.css
    │   └── globals.css
    └── next.config.ts    # turbopack root fix for the monorepo layout
```

## Getting started

Prerequisites: **Node.js 20.9+** and **Python 3.10+** on the PATH.

```bash
# 1. one-time setup (installs npm deps, creates the Python venv, installs pip deps)
npm run setup

# 2. start both servers
npm run start
```

| URL                                | What it is                    |
| ---------------------------------- | ----------------------------- |
| http://localhost:3000              | Web UI (Next.js)              |
| http://localhost:8000              | Backend API (FastAPI)         |
| http://localhost:8000/docs         | Interactive API documentation |

## The API

### `POST /api/solve`

Request (root-finding method):

```json
{
  "method": "bisection",
  "equation": "x^3 - x - 2",
  "params": { "a": 1, "b": 2, "tolerance": 0.0001, "max_iterations": 50 }
}
```

Request (linear system):

```json
{
  "method": "gauss_jacobi",
  "system": [[4, 3, 0, 120], [3, 4, -1, 127.4], [0, -1, 4, 91.5]],
  "params": { "tolerance": 0.0001, "max_iterations": 50 }
}
```

Request (linear regression):

```json
{
  "method": "linear_regression",
  "data": [[1, 2], [2, 4], [3, 5], [4, 4]],
  "params": {}
}
```

Params are method-dependent: `a`, `b` for Bisection; `x0`, `x1` for Secant;
`x0` and `delta` (default `0.01`) for Modified Secant; `tolerance`
(default `0.0001`) and `max_iterations` (default `50`) where applicable.
Linear regression does not use these params.

Success response:

```json
{
  "method": "bisection",
  "equation": "x^3 - x - 2",
  "root": 1.5213797,
  "iterations": 14,
  "error": 0.00006103515625,
  "converged": true,
  "steps": [
    { "i": 1, "a": 1.0, "b": 2.0, "c": 1.5, "fc": -0.125, "error": 0.5 },
    ...
  ],
  "graph": { "root": 1.5213797, "points": [[0.9, -1.271], [0.91, -1.256], ...] }
}
```

For Gauss-Jacobi the response has `solution` (the x vector) instead of
`root`, and no `graph`.

Linear regression response:

```json
{
  "method": "linear_regression",
  "coefficients": [2.0, 0.7],
  "r2": 0.515789,
  "n_points": 4,
  "iterations": 0,
  "error": 0.758288,
  "converged": true,
  "steps": [
    { "i": 1, "x": 1, "y": 2, "yhat": 2.7, "residual": -0.7 },
    ...
  ],
  "graph": {
    "root": null,
    "points": [],
    "scatter": [[1, 2], [2, 4], [3, 5], [4, 4]],
    "line": [[1, 2.7], [4, 4.8]]
  }
}
```

`coefficients` is `[intercept, slope]` for the fitted line `y = a + b·x`, and
`error` is the root-mean-square error (RMSE). `iterations` is `0` because the
fit is computed directly; `n_points` is the number of data points.

Step column keys by method:

- Bisection: `i, a, b, c, fc, error`
- Secant: `i, xnm1, xn, xnp1, fxn, error`
- Modified Secant: `i, xn, fxn, f2, error`
- Gauss-Jacobi: `i, v0.., error` (`v0..v{n-1}` are `x1..xn`)
- Linear Regression: `i, x, y, ŷ, residual`

Failure (HTTP 400):

```json
{ "detail": { "message": "No root exists in the given interval (f(a) and f(b) have the same sign)" } }
```

The UI shows the `message` from the backend in a red box. Server messages include:

- `No root exists in the given interval (f(a) and f(b) have the same sign)`
- `Invalid equation: ...`
- `A zero element on the diagonal, Gauss-Jacobi cannot solve this system`
- `Tolerance was not reached within the maximum number of iterations`
- divergence / zero-denominator messages for Secant and Modified Secant
- `Linear regression requires at least 2 data points`
- `Each data row must contain exactly 2 numbers: x and y`
- `Linear regression requires at least two different x values`

If the request never reaches the server (network error), the UI shows
*"Could not reach the server, please try again"*.

Examples with curl:

```bash
curl -X POST http://localhost:8000/api/solve \
  -H "Content-Type: application/json" \
  -d '{"method": "modified_secant", "equation": "x^3 - x - 2", "params": {"x0": 1.5, "delta": 0.01}}'

curl -X POST http://localhost:8000/api/solve \
  -H "Content-Type: application/json" \
  -d '{"method": "linear_regression", "data": [[1, 2], [2, 4], [3, 5], [4, 4]], "params": {}}'
```

### Supported equation syntax

The backend parses the equation with Python's `ast` module (never `eval`),
so only a safe subset is allowed:

- variable `x`, constants `pi`, `e`, `tau`
- operators `+ - * / ^ %` (`^` is treated as a power, `**`)
- functions `sin cos tan asin acos atan sinh cosh tanh exp log ln sqrt abs pow`
- integer/decimal numeric literals

Examples: `x^3 - x - 2`, `x - cos(x)`, `exp(x) - 3`, `x^2 - 4*sin(x)`.

## How the methods are computed

- **Bisection**: repeatedly bisect `[a, b]`, keep the half where the sign of
  `f` changes. Error per row is `|b − a| / 2`.
- **Gauss-Jacobi**: `x_i^(k+1) = (b_i − Σ_{j≠i} A[i][j]·x_j^(k)) / A[i][i]`,
  computing every new value from the previous iteration only.
- **Linear Regression**: `b = Σ(x − x̄)(y − ȳ) / Σ(x − x̄)²` and
  `a = ȳ − b·x̄`, giving the least-squares line `y = a + b·x`.
- **Secant**: `x_{k+1} = x_k − f(x_k)·(x_k − x_{k-1}) / (f(x_k) − f(x_{k-1}))`.
- **Modified Secant**: `x_{k+1} = x_k − δ·x_k·f(x_k) / (f(x_k + δ·x_k) − f(x_k))`
  with δ (default `0.01`) from the Delta field.

## Tech stack

- **Frontend:** Next.js 16 (App Router), React 19, TypeScript, CSS Modules,
  Inter via `next/font/google`, no extra chart library (the plot is plain SVG).
- **Backend:** FastAPI + uvicorn, Pydantic models for request validation,
  CORS middleware so the dev server on port 3000 can call the API on port 8000.
- **Root orchestration:** `concurrently` runs both dev servers with
  `npm run start`.

## Git

```bash
# repository: https://github.com/mostafaelgndy-ai/5_algorithms
git add .
git commit -m "Add solver UI, /api/solve endpoint and README"
git push origin master
```
