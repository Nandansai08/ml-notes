# CS229 Lecture 2: Linear Regression and Gradient Descent

**Course:** Stanford CS229 Machine Learning (Andrew Ng, Autumn 2018)
**Video:** [Lecture 2 on YouTube](https://www.youtube.com/playlist?list=PLoROMvodv4rMiGQp3WXShtMGgzqpfVfbU)
**Official notes:** [Supervised learning notes (Autumn 2018)](https://cs229.stanford.edu/syllabus-autumn2018.html), sections 1–2
**Date watched:** 2026-12-01

---

## 1. The idea in 3 lines

Linear regression predicts a number $y$ as a **weighted sum of the input features**.
We pick the weights $\theta$ that make the **squared error** on the training data as small as possible.
Two ways to find them: **gradient descent** (iterative) or the **normal equation** (one formula).

---

## 2. Supervised learning setup and notation

The learning process:

```
training set → learning algorithm → hypothesis h
new input x → h → predicted y
```

Running example: **predicting house prices**.

| Size (ft²) $x_1$ | Bedrooms $x_2$ | Price (\$1000s) $y$ |
|---|---|---|
| 2104 | 3 | 400 |
| 1416 | 2 | 232 |
| 1534 | 3 | 315 |
| ... | ... | ... |

| Symbol | Meaning |
|---|---|
| $m$ | number of training examples (rows) |
| $n$ | number of features (columns, excluding $y$) |
| $x^{(i)}$ | features of the $i$-th example (a vector) |
| $x^{(i)}_j$ | value of feature $j$ in example $i$ |
| $y^{(i)}$ | target (label) of the $i$-th example |
| $(x^{(i)}, y^{(i)})$ | the $i$-th training example |
| $\theta$ | parameters (weights) the algorithm learns |

**Gotcha:** the superscript $(i)$ is an **index**, not a power. $x^{(2)}$ means "the 2nd example", not $x$ squared.

---

## 3. The hypothesis

With one feature: $h_\theta(x) = \theta_0 + \theta_1 x_1$, a straight line.

With $n$ features:

```math
h_\theta(x) = \theta_0 + \theta_1 x_1 + \theta_2 x_2 + \dots + \theta_n x_n
```

**Trick:** define $x_0 = 1$ (the intercept feature). Then

```math
h_\theta(x) = \sum_{j=0}^{n} \theta_j x_j = \theta^T x
```

where $\theta = [\theta_0, \dots, \theta_n]^T$ and $x = [x_0, \dots, x_n]^T$ are both $(n+1)$-dimensional vectors.

---

## 4. The cost function

We want $h_\theta(x^{(i)}) \approx y^{(i)}$ for every training example. Measure the error with **least squares**:

```math
J(\theta) = \frac{1}{2} \sum_{i=1}^{m} \left( h_\theta(x^{(i)}) - y^{(i)} \right)^2
```

Goal: $\displaystyle \min_\theta J(\theta)$.

- **Why squared?** Penalises big errors more than small ones, and is smooth (easy to differentiate). Lecture 3 gives a probabilistic justification: least squares falls out of assuming Gaussian noise.
- **Why the $\frac{1}{2}$?** Purely for convenience: it cancels the 2 that appears when you differentiate.

---

## 5. Gradient descent

Start with some $\theta$ (for example all zeros) and repeatedly take a step **downhill** on $J$:

```math
\theta_j := \theta_j - \alpha \frac{\partial}{\partial \theta_j} J(\theta) \quad \text{(for all } j \text{ simultaneously)}
```

- $\alpha$ = **learning rate** (step size).
- $:=$ means assignment (overwrite), not equality.

### Derivation (one training example)

For a single example $(x, y)$, $J(\theta) = \frac{1}{2}(h_\theta(x) - y)^2$:

```math
\begin{aligned}
\frac{\partial}{\partial \theta_j} J(\theta)
&= \frac{\partial}{\partial \theta_j} \frac{1}{2} \left( h_\theta(x) - y \right)^2 \\
&= 2 \cdot \frac{1}{2} \left( h_\theta(x) - y \right) \cdot \frac{\partial}{\partial \theta_j} \left( h_\theta(x) - y \right) && \text{(chain rule)} \\
&= \left( h_\theta(x) - y \right) \cdot \frac{\partial}{\partial \theta_j} \left( \sum_{k=0}^{n} \theta_k x_k - y \right) \\
&= \left( h_\theta(x) - y \right) x_j && \text{(only the } k=j \text{ term depends on } \theta_j)
\end{aligned}
```

### The update rule (LMS / Widrow–Hoff rule)

Summing over all $m$ examples gives **batch gradient descent**:

```math
\theta_j := \theta_j - \alpha \sum_{i=1}^{m} \left( h_\theta(x^{(i)}) - y^{(i)} \right) x^{(i)}_j
```

Repeat until convergence.

**Intuition:** the update is proportional to the **error** $(h_\theta(x) - y)$.
- Prediction already close to $y$ → tiny update.
- Prediction way off → big update.

### Choosing the learning rate $\alpha$

| $\alpha$ too small | $\alpha$ too large |
|---|---|
| Converges, but very slowly | Overshoots the minimum, can diverge ($J$ grows) |

In practice, try values on a log scale (0.001, 0.003, 0.01, 0.03, ...) and plot $J(\theta)$ against iterations. It should go down every iteration.

### Why gradient descent finds the best $\theta$ here

For linear regression, $J(\theta)$ is a **convex quadratic**: a bowl shape with **one global minimum** and **no local minima**. So gradient descent (with a reasonable $\alpha$) always reaches the global minimum.
(For neural networks this is **not** true; $J$ has many local minima there.)

---

## 6. Batch vs stochastic gradient descent

**Batch GD:** every single update looks at **all $m$ examples**.
- Slow when $m$ is huge (millions of houses → millions of terms per step).

**Stochastic GD (SGD):** update using **one example at a time**:

```
Repeat {
  for i = 1 to m {
    θ_j := θ_j − α (h_θ(x⁽ⁱ⁾) − y⁽ⁱ⁾) x_j⁽ⁱ⁾    (for every j)
  }
}
```

| | Batch GD | Stochastic GD |
|---|---|---|
| Data per update | All $m$ examples | 1 example |
| Speed per step | Slow for big $m$ | Fast |
| Path to minimum | Smooth | Noisy, zig-zags |
| Ends at | The exact minimum | Oscillates near it |
| Use when | Small datasets | Large datasets (almost always in practice) |

**Tip:** slowly decreasing $\alpha$ over time makes SGD settle closer to the minimum.
In deep learning, people mostly use **mini-batch** GD (for example 32–256 examples per step), a middle ground between the two.

---

## 7. The normal equation (closed-form solution)

For linear regression only, you can solve for the optimal $\theta$ **in one step**, with no iterations and no $\alpha$.

Stack the data into matrices:

```math
X = \begin{bmatrix} — (x^{(1)})^T — \\ — (x^{(2)})^T — \\ \vdots \\ — (x^{(m)})^T — \end{bmatrix} \in \mathbb{R}^{m \times (n+1)}, \qquad
\vec{y} = \begin{bmatrix} y^{(1)} \\ y^{(2)} \\ \vdots \\ y^{(m)} \end{bmatrix} \in \mathbb{R}^{m}
```

Then $X\theta - \vec{y}$ is the vector of all errors, and

```math
J(\theta) = \frac{1}{2} (X\theta - \vec{y})^T (X\theta - \vec{y})
```

Take the gradient, set it to zero:

```math
\nabla_\theta J(\theta) = X^T X \theta - X^T \vec{y} = 0
```

```math
\boxed{\theta = (X^T X)^{-1} X^T \vec{y}}
```

### Matrix derivative tools used in the lecture

- For $f: \mathbb{R}^{m \times n} \to \mathbb{R}$, $\nabla_A f(A)$ is the matrix of partial derivatives $\frac{\partial f}{\partial A_{ij}}$.
- **Trace:** $\operatorname{tr} A = \sum_i A_{ii}$ (sum of the diagonal).
- Useful facts: $\operatorname{tr} AB = \operatorname{tr} BA$, $\operatorname{tr} A = \operatorname{tr} A^T$, $\nabla_A \operatorname{tr} AB = B^T$, $\nabla_A \operatorname{tr} A B A^T C = CAB + C^T A B^T$.

These let you differentiate $J(\theta)$ in matrix form without writing out sums. Full derivation in the official notes, section 2.

### Gradient descent vs normal equation

| | Gradient descent | Normal equation |
|---|---|---|
| Need to choose $\alpha$? | Yes | No |
| Iterations | Many | None |
| Cost | Fine even for huge $n$ | Inverting $X^T X$ is roughly $O(n^3)$, slow when $n$ is large (10,000+ features) |
| Works for other models? | Yes (logistic regression, neural nets, ...) | Only linear regression |

**Gotcha:** if $X^T X$ isn't invertible (for example two features are copies of each other, or more features than examples), use the pseudo-inverse (`np.linalg.pinv`) or remove redundant features.

---

## 8. Things to verify by hand

- [x] Derive $\frac{\partial J}{\partial \theta_j} = (h_\theta(x) - y)\, x_j$ for one example (done above).
- [ ] Derive the normal equation from $\nabla_\theta J(\theta) = 0$ using the trace facts.
- [ ] Check the dimensions: $X$ is $m \times (n+1)$, $\theta$ is $(n+1) \times 1$, so $X\theta$ is $m \times 1$, the same as $\vec{y}$. ✓

---

## 9. Questions / to look up

- [ ] Why does least squares correspond to Gaussian noise? (Lecture 3: probabilistic interpretation)
- [ ] When is SGD guaranteed to converge? (decreasing learning rate schedules)
- [ ] Why does feature scaling make gradient descent converge faster?

---

## 10. Link to code

Implement these in a notebook (about 30 minutes):

```python
import numpy as np

def batch_gd(X, y, alpha=0.01, iters=1000):
    """X: (m, n+1) with a column of ones; y: (m,)"""
    theta = np.zeros(X.shape[1])
    for _ in range(iters):
        error = X @ theta - y          # (m,): h(x_i) - y_i for all i
        theta -= alpha * X.T @ error   # sum over i of error_i * x_i
    return theta

def normal_equation(X, y):
    return np.linalg.pinv(X.T @ X) @ X.T @ y
```

Check that both give (almost) the same $\theta$ on a small dataset.

- **Zoomcamp module 2** builds exactly this in plain NumPy, with no sklearn: the normal equation (plus regularization) to predict car fuel efficiency → [my homework notebook](../zoomcamp/02-regression-homework.ipynb).
- Optional, outside Zoomcamp: sklearn's `LinearRegression` does the same thing with a closed-form solver, and `SGDRegressor` uses stochastic gradient descent. Worth knowing for later, but module 2 deliberately avoids it so you see the math.

---

**Next:** Lecture 3: locally weighted regression, probabilistic interpretation of least squares, logistic regression, Newton's method.
