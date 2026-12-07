# Legendre–Jacobi 2D Spectral Solver for Homogenized Boundary-Value Problems

A Python implementation (designed for **Google Colab** and standard Python environments) of a 2D spectral Galerkin/collocation solver using Legendre-difference basis functions $\phi_i(x)$ and Jacobi test functions $\psi_j(x)$ on the square domain $[0, L]^2$.

## Mathematical Overview

- **Basis functions** ($i \ge 0$, mapped $\xi = \frac{2x}{L} - 1 \in [-1, 1]$):
  $$\phi_i(x) = P_i(\xi) - P_{i+2}(\xi)$$
- **Test functions** ($j \ge 0$):
  $$\psi_j(x) = P_j^{(1,1)}(\xi)$$
- **Weight function:**
  $$w(z) = z(L - z)$$
- **Boundary homogenization:** For $v(x, y) = \sin(x)\sinh(y)$ on $[0, L]^2$, a boundary-matching lifting function subtracts boundary values so $v_{\text{hom}}(x, y) = 0$ on $\partial([0, L]^2)$, yielding the source term:
  $$S(x, y) = \frac{\partial^2 v_{\text{hom}}}{\partial x^2} + \frac{\partial^2 v_{\text{hom}}}{\partial y^2} = \frac{y \sin(x)\sinh(L) - x \sin(L)\sinh(y)}{L}$$
- **Discrete linear system:** Assembles the $(n+1)^2 \times (n+1)^2$ system using closed-form block coefficients $a(i, r)$, $b(j, s)$, $H_x$, and $H_y$ and solves directly for expansion coefficients $c_{i,j}$.

## Installation & Requirements

Install dependencies in a local environment or Google Colab cell:

```bash
pip install numpy scipy matplotlib
```

Tested with:
- Python $\ge 3.10$
- `numpy`
- `scipy`
- `matplotlib`

## Usage in Google Colab

1. Open a new notebook in [Google Colab](https://colab.research.google.com/).
2. Paste the code from `legendre_jacobi_2d_solver.py` into a cell (or split by `# %%` sections).
3. Run all cells (`Runtime` $\rightarrow$ `Run all`).

The script will:
1. Verify the integral identities for $i, j \in \{0, 1, 2, 3\}$ and confirm homogeneous boundary conditions.
2. Solve for coefficients $c_{i,j}$ at polynomial order $n = 5$ and domain length $L = 1$.
3. Print diagonal pointwise errors `Error[0.1*k, 0.1*k]` for $k = 1, \dots, 9$.
4. Render a 3D surface plot of $|v_{\text{hom}}(x, y) - \text{app}(x, y)|$ over $[0, 1]^2$.

## Key Parameters

| Parameter | Default | Description |
| :--- | :--- | :--- |
| `n` | `5` | Maximum polynomial index ($0 \le i, j \le n$; $(n+1)^2 = 36$ unknowns) |
| `L` | `1.0` | Domain side length for $[0, L] \times [0, L]$ |

## Citation & Reproducibility

If you archive this code on Zenodo or GitHub and cite it in a preprint or paper, include the repository URL, release tag, and Zenodo DOI alongside the mathematical formulation above.

## License

Released under the MIT License unless otherwise specified in your repository `LICENSE` file.