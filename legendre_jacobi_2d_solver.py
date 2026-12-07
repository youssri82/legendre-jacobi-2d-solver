"""2D Spectral Galerkin/Collocation Solver Using Legendre and Jacobi Polynomials.

This module implements a 2D spectral solver on the square domain [0, L]^2 using:
- Legendre-difference basis functions phi_i(x) = P_i(2x/L - 1) - P_{i+2}(2x/L - 1)
- Jacobi test functions psi_j(x) = P_j^{(1,1)}(2x/L - 1)
- Boundary homogenization for v(x, y) = sin(x) * sinh(y)

Designed for straightforward execution in Google Colab as well as standard Python
scripts.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import scipy.special as sp
from scipy.integrate import dblquad, quad


def phi(i: int, x: float | np.ndarray, length: float = 1.0) -> float | np.ndarray:
    """Evaluate the i-th Legendre-difference basis function on [0, length].

    Defines xi = 2*x/L - 1 and computes P_i(xi) - P_{i+2}(xi), where P_k is the
    Legendre polynomial of degree k.

    Args:
        i: Non-negative basis index (i >= 0).
        x: Evaluation coordinate(s) in [0, length], scalar or NumPy array.
        length: Domain side length L (> 0). Defaults to 1.0.

    Returns:
        Basis function value(s) matching the shape of x.
    """
    xi = 2.0 * x / length - 1.0
    return sp.eval_legendre(i, xi) - sp.eval_legendre(i + 2, xi)


def psi(i: int, x: float | np.ndarray, length: float = 1.0) -> float | np.ndarray:
    """Evaluate the i-th Jacobi test function P_i^{(1, 1)}(2*x/L - 1).

    Args:
        i: Non-negative test index (i >= 0).
        x: Evaluation coordinate(s) in [0, length], scalar or NumPy array.
        length: Domain side length L (> 0). Defaults to 1.0.

    Returns:
        Jacobi polynomial value(s) matching the shape of x.
    """
    xi = 2.0 * x / length - 1.0
    return sp.eval_jacobi(i, 1.0, 1.0, xi)


def a_coeff(i: int, j: int, length: float = 1.0) -> float:
    """Compute the diagonal second-derivative inner-product coefficient a[i, j].

    Args:
        i: Row/basis index (i >= 0).
        j: Column/test index (j >= 0).
        length: Domain side length L. Defaults to 1.0.

    Returns:
        -2.0 * (i + 1) * length if i == j, otherwise 0.0.
    """
    return -2.0 * (i + 1) * length if i == j else 0.0


def b_coeff(i: int, j: int, length: float = 1.0) -> float:
    """Compute the band-structured mass/inner-product coefficient b[i, j].

    Args:
        i: Basis index (i >= 0).
        j: Test index (j >= 0).
        length: Domain side length L. Defaults to 1.0.

    Returns:
        Scaled coefficient proportional to L^3 for i == j or |i - j| == 2,
        and 0.0 for all other index pairs.
    """
    scale = length ** 3
    if i == j:
        return scale * (i + 1) / ((2 * i + 1) * (2 * i + 5))
    if i == j - 2:
        return scale * (-(i + 3) / (2.0 * (2 * i + 5) * (2 * i + 7)))
    if i == j + 2:
        return scale * (-(i - 1) / (2.0 * (2 * i + 1) * (2 * i - 1)))
    return 0.0


def hx_coeff(i: int, j: int, r: int, s: int, length: float = 1.0) -> float:
    """Compute the x-direction operator tensor entry Hx[i, j, r, s].

    Args:
        i: Basis index along x.
        j: Basis index along y.
        r: Test index along x.
        s: Test index along y.
        length: Domain side length L. Defaults to 1.0.

    Returns:
        Product a_coeff(i, r, length) * b_coeff(j, s, length).
    """
    return a_coeff(i, r, length) * b_coeff(j, s, length)


def hy_coeff(i: int, j: int, r: int, s: int, length: float = 1.0) -> float:
    """Compute the y-direction operator tensor entry Hy[i, j, r, s].

    Args:
        i: Basis index along x.
        j: Basis index along y.
        r: Test index along x.
        s: Test index along y.
        length: Domain side length L. Defaults to 1.0.

    Returns:
        Symmetric transpose entry hx_coeff(j, i, s, r, length).
    """
    return hx_coeff(j, i, s, r, length)


def v_orig(x: float | np.ndarray, y: float | np.ndarray) -> float | np.ndarray:
    """Evaluate the unhomogenized reference function v(x, y) = sin(x) * sinh(y).

    Args:
        x: x-coordinate(s), scalar or NumPy array.
        y: y-coordinate(s), scalar or NumPy array.

    Returns:
        Value(s) of sin(x) * sinh(y).
    """
    return np.sin(x) * np.sinh(y)


def w_weight(z: float | np.ndarray, length: float = 1.0) -> float | np.ndarray:
    """Evaluate the boundary-vanishing weight function w(z) = z * (L - z).

    Args:
        z: Coordinate(s) in [0, length], scalar or NumPy array.
        length: Domain side length L. Defaults to 1.0.

    Returns:
        Weight value(s) z * (length - z).
    """
    return z * (length - z)


def v_hom(
    x: float | np.ndarray, y: float | np.ndarray, length: float = 1.0
) -> float | np.ndarray:
    """Evaluate the homogenized target function v_hom(x, y) vanishing on [0, L]^2.

    Subtracts a boundary-matching lifting function from v_orig(x, y) so that
    v_hom evaluates to zero along x = 0, x = L, y = 0, and y = L.

    Args:
        x: x-coordinate(s) in [0, length], scalar or NumPy array.
        y: y-coordinate(s) in [0, length], scalar or NumPy array.
        length: Domain side length L. Defaults to 1.0.

    Returns:
        Homogenized function value(s).
    """
    lift = (
        -x * y * np.sin(length) * np.sinh(length)
        + length * y * np.sin(x) * np.sinh(length)
        + length * x * np.sin(length) * np.sinh(y)
    ) / (length ** 2)
    return v_orig(x, y) - lift


def s_source(
    x: float | np.ndarray, y: float | np.ndarray, length: float = 1.0
) -> float | np.ndarray:
    """Evaluate the Laplacian source term S(x, y) = (v_hom)_xx + (v_hom)_yy.

    Args:
        x: x-coordinate(s) in [0, length], scalar or NumPy array.
        y: y-coordinate(s) in [0, length], scalar or NumPy array.
        length: Domain side length L. Defaults to 1.0.

    Returns:
        Source term value(s) S(x, y).
    """
    return (
        y * np.sin(x) * np.sinh(length) - x * np.sin(length) * np.sinh(y)
    ) / length


def solve_coefficients(order: int = 5, length: float = 1.0) -> np.ndarray:
    """Assemble and solve the linear system for spectral coefficients c[i, j].

    Builds the (order + 1)^2 x (order + 1)^2 stiffness/mass matrix and right-hand
    side vector by integrating w(x)*w(y)*S(x, y)*psi_r(x)*psi_s(y) over [0, L]^2.

    Args:
        order: Maximum polynomial degree index n (0 <= i, j, r, s <= order).
            Defaults to 5.
        length: Domain side length L. Defaults to 1.0.

    Returns:
        Two-dimensional NumPy array of shape (order + 1, order + 1) containing
        solved coefficients c[i, j].
    """
    dim = (order + 1) ** 2
    k_mat = np.zeros((dim, dim), dtype=float)
    rhs_vec = np.zeros(dim, dtype=float)

    def flat_idx(r_idx: int, s_idx: int) -> int:
        return r_idx * (order + 1) + s_idx

    for r in range(order + 1):
        for s in range(order + 1):
            row = flat_idx(r, s)
            rhs_val, _ = dblquad(
                lambda y_val, x_val: (
                    w_weight(x_val, length)
                    * w_weight(y_val, length)
                    * s_source(x_val, y_val, length)
                    * psi(r, x_val, length)
                    * psi(s, y_val, length)
                ),
                0.0,
                length,
                0.0,
                length,
                epsabs=1e-13,
                epsrel=1e-13,
            )
            rhs_vec[row] = rhs_val

            for i in range(order + 1):
                for j in range(order + 1):
                    col = flat_idx(i, j)
                    k_mat[row, col] = hx_coeff(i, j, r, s, length) + hy_coeff(
                        i, j, r, s, length
                    )

    c_flat = np.linalg.solve(k_mat, rhs_vec)
    return c_flat.reshape((order + 1, order + 1))


def app_sol(
    x: float | np.ndarray,
    y: float | np.ndarray,
    coeffs: np.ndarray,
    order: int = 5,
    length: float = 1.0,
) -> float | np.ndarray:
    """Evaluate the tensor-product spectral approximation sum_{i,j} c[i,j]*phi_i(x)*phi_j(y).

    Args:
        x: x-coordinate(s) in [0, length], scalar or NumPy array.
        y: y-coordinate(s) in [0, length], scalar or NumPy array.
        coeffs: Coefficient matrix of shape (order + 1, order + 1).
        order: Maximum polynomial degree index n. Defaults to 5.
        length: Domain side length L. Defaults to 1.0.

    Returns:
        Approximated solution value(s) matching the broadcasted shape of x and y.
    """
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    phi_x = np.array([phi(i, x_arr, length) for i in range(order + 1)])
    phi_y = np.array([phi(j, y_arr, length) for j in range(order + 1)])
    return np.einsum("ij,i...,j...->...", coeffs, phi_x, phi_y)


def error_val(
    x: float | np.ndarray,
    y: float | np.ndarray,
    coeffs: np.ndarray,
    order: int = 5,
    length: float = 1.0,
) -> float | np.ndarray:
    """Compute pointwise absolute error |v_hom(x, y) - app_sol(x, y, coeffs)|.

    Args:
        x: x-coordinate(s) in [0, length], scalar or NumPy array.
        y: y-coordinate(s) in [0, length], scalar or NumPy array.
        coeffs: Coefficient matrix of shape (order + 1, order + 1).
        order: Maximum polynomial degree index n. Defaults to 5.
        length: Domain side length L. Defaults to 1.0.

    Returns:
        Absolute error value(s).
    """
    return np.abs(v_hom(x, y, length) - app_sol(x, y, coeffs, order, length))


def run_demo(order: int = 5, length: float = 1.0) -> None:
    """Run verification checks, solve the system, print errors, and plot 3D error.

    Args:
        order: Maximum polynomial degree index n. Defaults to 5.
        length: Domain side length L. Defaults to 1.0.
    """
    for i in range(4):
        for j in range(4):
            val_b, _ = quad(
                lambda x_val: phi(i, x_val, length)
                * psi(j, x_val, length)
                * x_val
                * (length - x_val),
                0.0,
                length,
                epsabs=1e-13,
                epsrel=1e-13,
            )
            denom_b = b_coeff(i, j, length)
            if denom_b != 0.0:
                print(f"B-identity ratio (i={i}, j={j}): {val_b / denom_b:.12f}")

    c_sol = solve_coefficients(order=order, length=length)

    print("\nDiagonal pointwise errors Error[0.1*k, 0.1*k]:")
    for k in range(1, 10):
        pt = k * 0.1 * length
        err = float(error_val(pt, pt, c_sol, order=order, length=length))
        print(f"Error[{pt:.2f}, {pt:.2f}] = {err:.6e}")

    grid_1d = np.linspace(0.0, length, 60)
    x_mesh, y_mesh = np.meshgrid(grid_1d, grid_1d)
    z_err = error_val(x_mesh, y_mesh, c_sol, order=order, length=length)

    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection="3d")
    surf = ax.plot_surface(x_mesh, y_mesh, z_err, cmap="viridis", edgecolor="none")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("Error[x, y]")
    ax.set_title("Pointwise Approximation Error |v_hom(x, y) - app(x, y)|")
    fig.colorbar(surf, ax=ax, shrink=0.6, pad=0.1, label="Absolute Error")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    run_demo(order=5, length=1.0)