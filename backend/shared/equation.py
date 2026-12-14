"""Safely turn the text of an equation (like "x^3 - x - 2") into a function f(x)."""

import ast
import math
import operator

# ---------------------------------------------------------------------------
# Whitelists: the ONLY things the user is allowed to type
# ---------------------------------------------------------------------------

# Functions allowed in an equation, e.g. sin(x), sqrt(x), ln(x)
ALLOWED_FUNCTIONS = {
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "asin": math.asin,
    "acos": math.acos,
    "atan": math.atan,
    "sinh": math.sinh,
    "cosh": math.cosh,
    "tanh": math.tanh,
    "exp": math.exp,
    "log": math.log,
    "ln": math.log,  # ln is the same as log
    "sqrt": math.sqrt,
    "abs": abs,
    "pow": pow,
}

# Names allowed in an equation (x is replaced with a real number later)
ALLOWED_NAMES = {
    "x": None,  # x has no fixed value, we give it one every time we calculate
    "pi": math.pi,
    "e": math.e,
    "tau": math.tau,
}

# Math operators allowed between two numbers: + - * / ** %
ALLOWED_BINARY_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
}

# Operators allowed in front of one number: +x and -x
ALLOWED_UNARY_OPERATORS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

# Strange characters people paste from Word or websites, and what they really mean.
# Example: a fancy minus sign "−" looks like "-" but Python cannot read it.
CHARACTER_FIXES = {
    "\u2212": "-",   # minus sign
    "\u2012": "-",   # figure dash
    "\u2013": "-",   # en dash
    "\u2014": "-",   # em dash
    "\u2015": "-",   # horizontal bar
    "\u00d7": "*",   # multiplication sign ×
    "\u22c5": "*",   # dot operator ⋅
    "\u00b7": "*",   # middle dot ·
    "\u00f7": "/",   # division sign ÷
    "\uff0b": "+",   # fullwidth plus
    "\uff0d": "-",   # fullwidth minus
    "\u00b2": "^2",  # x² -> x^2
    "\u00b3": "^3",  # x³ -> x^3
    "\u2070": "^0",
    "\u2074": "^4",
    "\u2075": "^5",
    "\u2076": "^6",
    "\u2077": "^7",
    "\u2078": "^8",
    "\u2079": "^9",
}


class InvalidEquation(Exception):
    """Raised when the user's equation is not allowed or cannot be understood."""
    pass


# ---------------------------------------------------------------------------
# Step 1: check that the equation only contains allowed things
# ---------------------------------------------------------------------------
# Python reads the text and builds a "tree" (AST). Example: 2*x + 1 becomes
#
#           +
#          / \
#         *   1
#        / \
#       2   x
#
# "node" means one piece of that tree. We visit every piece and reject
# anything that is not in our whitelists.


def check_node(node):
    # A calculation between two parts, like  a + b
    if isinstance(node, ast.BinOp):
        if type(node.op) not in ALLOWED_BINARY_OPERATORS:
            raise InvalidEquation("unsupported operator")
        check_node(node.left)   # check the left part
        check_node(node.right)  # check the right part

    # A sign in front of one part, like  -x
    elif isinstance(node, ast.UnaryOp):
        if type(node.op) not in ALLOWED_UNARY_OPERATORS:
            raise InvalidEquation("unsupported unary operator")
        check_node(node.operand)

    # A plain number, like  2  or  3.5
    elif isinstance(node, ast.Constant):
        # only int and float are allowed (no text, and True/False are rejected)
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise InvalidEquation("only numeric constants are allowed")

    # A name, like  x  or  pi
    elif isinstance(node, ast.Name):
        if node.id not in ALLOWED_NAMES:
            raise InvalidEquation(f"unknown symbol: {node.id}")

    # A function call, like  sin(x)
    elif isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in ALLOWED_FUNCTIONS:
            raise InvalidEquation("unknown function")
        if node.keywords:
            raise InvalidEquation("keyword arguments are not allowed")
        for argument in node.args:
            check_node(argument)  # check what is inside the brackets

    # Anything else is not allowed
    else:
        raise InvalidEquation("unsupported syntax")


# ---------------------------------------------------------------------------
# Step 2: calculate the value of the equation for a given x
# ---------------------------------------------------------------------------


def calculate_node(node, x):
    """Calculate one piece of the tree (this runs after check_node approved it)."""

    # a + b, a * b, ... -> calculate both sides, then apply the operator
    if isinstance(node, ast.BinOp):
        left = calculate_node(node.left, x)
        right = calculate_node(node.right, x)
        operation = ALLOWED_BINARY_OPERATORS[type(node.op)]
        return operation(left, right)

    # -a or +a
    if isinstance(node, ast.UnaryOp):
        value = calculate_node(node.operand, x)
        operation = ALLOWED_UNARY_OPERATORS[type(node.op)]
        return operation(value)

    # a plain number
    if isinstance(node, ast.Constant):
        return float(node.value)       # type: ignore

    # a name: x gets the current number, pi / e / tau use their fixed values
    if isinstance(node, ast.Name):
        if node.id == "x":
            return x
        return ALLOWED_NAMES[node.id]

    # a function call like sin(...): calculate the inside first, then call it
    if isinstance(node, ast.Call):
        function = ALLOWED_FUNCTIONS[node.func.id]       # type: ignore
        arguments = []
        for argument in node.args:
            arguments.append(calculate_node(argument, x))
        return function(*arguments)

    raise InvalidEquation("unsupported syntax")


# ---------------------------------------------------------------------------
# Step 3: the main function used by the rest of the project
# ---------------------------------------------------------------------------


def make_function(equation):
    """Turn the equation text into a function f(x).

    Example:
        f = make_function("x^2 - 4")
        f(3)   # gives 5.0
    """

    # Clean the text: remove spaces at the ends and use lowercase
    text = equation.strip().lower()

    # Replace strange pasted characters with normal ones
    for old, new in CHARACTER_FIXES.items():
        text = text.replace(old, new)

    # Python uses ** for power (not ^), and we remove any "=" the user typed
    text = text.replace("^", "**")
    text = text.replace("=", "")

    if text == "":
        raise InvalidEquation("the equation is empty")

    # Let Python read the text and build the tree
    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError as exc:
        raise InvalidEquation("check the syntax (e.g. x^3 - x - 2)") from exc

    # Make sure the tree only contains allowed things
    check_node(tree.body)

    # This is the function we give back. It remembers the tree from above.
    def f(x):
        try:
            value = calculate_node(tree.body, x)
        except (ZeroDivisionError, ValueError, OverflowError):
            # 1/0, sqrt(-2), log(-1), exp(1000) ... cannot be calculated.
            # We return "nan" (not a number) so the algorithms can skip it.
            return math.nan

        # A result like (-2) ** 0.5 is a complex number: not supported
        if isinstance(value, complex):
            return math.nan

        return float(value)

    return f