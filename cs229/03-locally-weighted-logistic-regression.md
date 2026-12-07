# CS229 Lecture 3: Locally Weighted and Logistic Regression

**Course:** Stanford CS229 Machine Learning (Andrew Ng, Autumn 2018)
**Video:** [Lecture 3 on YouTube](https://www.youtube.com/playlist?list=PLoROMvodv4rMiGQp3WXShtMGgzqpfVfbU)
**Official notes:** [Supervised learning notes (Autumn 2018)](https://cs229.stanford.edu/syllabus-autumn2018.html), Part I §3–4 and Part II
**Date watched:** 2026-12-06

---

## 1. The idea in 3 lines

**Locally weighted regression** fits a fresh straight line around each point you want to predict, so it can follow curved data without you choosing features.
Least squares isn't arbitrary: it's what you get from **maximum likelihood** if the noise is Gaussian.
**Logistic regression** does classification ($y \in \{0,1\}$) by squashing $\theta^T x$ through a **sigmoid** to get a probability, and is trained with gradient ascent or **Newton's method**.

---

## 2. Locally weighted regression (LWR)

### Parametric vs non-parametric

| | Parametric (e.g. linear regression) | Non-parametric (e.g. LWR) |
|---|---|---|
| Parameters | Fixed number of $\theta$s | Grows with the amount of data |
| After training | Can throw away the data, keep $\theta$ | Must **keep all the data** |
| Prediction cost | Cheap: $\theta^T x$ | Expensive: refit for every query point |

### How it works

To predict at a query point $x$:

1. Fit $\theta$ to minimise a **weighted** squared error:

```math
\sum_{i=1}^{m} w^{(i)} \left( y^{(i)} - \theta^T x^{(i)} \right)^2
```

2. Output $\theta^T x$.

The weights:

```math
w^{(i)} = \exp\left( -\frac{(x^{(i)} - x)^2}{2\tau^2} \right)
```

- $x^{(i)}$ **close** to $x$ → $w^{(i)} \approx 1$ → matters a lot.
- $x^{(i)}$ **far** from $x$ → $w^{(i)} \approx 0$ → ignored.

Looks like a Gaussian bell curve centred at the query point, but it's **not** a probability, just a weighting shape.

### Bandwidth $\tau$

| $\tau$ too small | $\tau$ too large |
|---|---|
| Only the nearest points count → wiggly fit → **overfitting** | Almost all points count equally → nearly a straight line → **underfitting** |

**When to use it:** low-dimensional data (a few features), lots of data, and you don't want to hand-design features. It scales badly to many features.

---

## 3. Probabilistic interpretation: why least squares?

Assume each target is a linear function plus noise:

```math
y^{(i)} = \theta^T x^{(i)} + \epsilon^{(i)}, \qquad \epsilon^{(i)} \sim \mathcal{N}(0, \sigma^2) \text{ i.i.d.}
```

(i.i.d. = independently and identically distributed: errors don't affect each other and all come from the same distribution.)

So

```math
p(y^{(i)} \mid x^{(i)}; \theta) = \frac{1}{\sqrt{2\pi}\sigma} \exp\left( -\frac{(y^{(i)} - \theta^T x^{(i)})^2}{2\sigma^2} \right)
```

**Notation gotcha:** the semicolon in $p(y \mid x; \theta)$ means "$\theta$ is a parameter", not a random variable we condition on.

### Likelihood and maximum likelihood

**Likelihood** = probability of the data, viewed as a function of $\theta$:

```math
L(\theta) = \prod_{i=1}^{m} p(y^{(i)} \mid x^{(i)}; \theta)
```

**Maximum likelihood estimation (MLE):** pick the $\theta$ that makes the observed data most probable.

Products are messy, so take the log (same maximiser, because log is increasing):

```math
\begin{aligned}
\ell(\theta) = \log L(\theta)
&= \sum_{i=1}^{m} \log \left[ \frac{1}{\sqrt{2\pi}\sigma} \exp\left( -\frac{(y^{(i)} - \theta^T x^{(i)})^2}{2\sigma^2} \right) \right] \\
&= m \log \frac{1}{\sqrt{2\pi}\sigma} \;-\; \frac{1}{\sigma^2} \cdot \underbrace{\frac{1}{2} \sum_{i=1}^{m} \left( y^{(i)} - \theta^T x^{(i)} \right)^2}_{J(\theta)}
\end{aligned}
```

The first term doesn't depend on $\theta$. So **maximising $\ell(\theta)$ ⟺ minimising $J(\theta)$**, the least-squares cost from Lecture 2.

**Takeaway:** least squares = maximum likelihood under Gaussian noise. Also, $\sigma^2$ doesn't affect the best $\theta$.

---

## 4. Logistic regression (classification)

### Why not linear regression for classification?

- It outputs values far below 0 or above 1, which make no sense as class labels.
- One extreme point far to the right shifts the line and moves the decision boundary badly.

### The hypothesis: sigmoid

```math
h_\theta(x) = g(\theta^T x) = \frac{1}{1 + e^{-\theta^T x}}, \qquad g(z) = \frac{1}{1 + e^{-z}}
```

- $g(z) \in (0, 1)$, $g(0) = 0.5$, $g(z) \to 1$ as $z \to \infty$, $g(z) \to 0$ as $z \to -\infty$.
- Useful derivative: $g'(z) = g(z)\,(1 - g(z))$.

**Interpretation:** $h_\theta(x)$ = estimated probability that $y = 1$.

```math
P(y = 1 \mid x; \theta) = h_\theta(x), \qquad P(y = 0 \mid x; \theta) = 1 - h_\theta(x)
```

Compact form (works for $y \in \{0, 1\}$):

```math
p(y \mid x; \theta) = h_\theta(x)^{\,y} \left( 1 - h_\theta(x) \right)^{1-y}
```

Predict 1 if $h_\theta(x) \ge 0.5$, i.e. if $\theta^T x \ge 0$. So the **decision boundary is $\theta^T x = 0$**, a straight line (or plane).

### Log-likelihood

```math
\ell(\theta) = \sum_{i=1}^{m} \left[ y^{(i)} \log h_\theta(x^{(i)}) + (1 - y^{(i)}) \log \left( 1 - h_\theta(x^{(i)}) \right) \right]
```

(Its negative is the **binary cross-entropy / log loss** used everywhere in ML, including sklearn and neural networks.)

### Derivation of the gradient (one example)

Using $g' = g(1-g)$ and writing $h = g(\theta^T x)$:

```math
\begin{aligned}
\frac{\partial \ell}{\partial \theta_j}
&= \left( \frac{y}{h} - \frac{1-y}{1-h} \right) \frac{\partial h}{\partial \theta_j} \\
&= \left( \frac{y}{h} - \frac{1-y}{1-h} \right) h (1-h)\, x_j \\
&= \big( y(1-h) - (1-y)h \big) x_j \\
&= (y - h_\theta(x))\, x_j
\end{aligned}
```

### Update rule: gradient **ascent** (we maximise $\ell$)

```math
\theta_j := \theta_j + \alpha \sum_{i=1}^{m} \left( y^{(i)} - h_\theta(x^{(i)}) \right) x^{(i)}_j
```

**Surprise:** this looks **identical** to the linear regression (LMS) rule, but $h_\theta$ is now the sigmoid, so it's a different algorithm. Lecture 4 (generalised linear models) explains why they share the same form.

**Good news:** $\ell(\theta)$ for logistic regression is **concave**, so there's one global maximum and no local maxima.

**There's no normal equation here.** You have to use an iterative method.

---

## 5. Newton's method

A faster alternative to gradient ascent.

### One dimension: finding a zero

To find $\theta$ where $f(\theta) = 0$: draw the tangent line at the current point, jump to where it crosses zero, and repeat.

```math
\theta := \theta - \frac{f(\theta)}{f'(\theta)}
```

### For maximising $\ell$

The maximum is where $\ell'(\theta) = 0$, so apply Newton with $f = \ell'$:

```math
\theta := \theta - \frac{\ell'(\theta)}{\ell''(\theta)}
```

### Vector version (Newton–Raphson)

```math
\theta := \theta - H^{-1} \nabla_\theta \ell(\theta), \qquad H_{jk} = \frac{\partial^2 \ell}{\partial \theta_j \, \partial \theta_k}
```

$H$ is the **Hessian**, the $(n+1) \times (n+1)$ matrix of second derivatives.

### Gradient ascent vs Newton's method

| | Gradient ascent | Newton's method |
|---|---|---|
| Iterations needed | Many (hundreds or thousands) | Few (often about 10) |
| Convergence | Linear | **Quadratic**: correct digits roughly double each step (0.01 → 0.0001 → 0.00000001) |
| Cost per iteration | Cheap | Expensive: invert an $(n+1) \times (n+1)$ Hessian, about $O(n^3)$ |
| Learning rate $\alpha$? | Must choose | Not needed |
| Use when | Many features (thousands or more) | Few features (say up to ~50, or a few hundred) |

---

## 6. Things to verify by hand

- [x] Derive $\frac{\partial \ell}{\partial \theta_j} = (y - h_\theta(x))\, x_j$ for logistic regression (done above).
- [ ] Prove $g'(z) = g(z)(1 - g(z))$ yourself.
- [ ] Show maximising the Gaussian log-likelihood gives least squares (redo section 3 without looking).
- [ ] Do 3 Newton steps by hand for $f(\theta) = \theta^2 - 2$ starting at $\theta = 1$, and watch it converge to $\sqrt{2}$.

---

## 7. Questions / to look up

- [ ] Why do logistic and linear regression share the same update form? (Lecture 4: generalised linear models and the exponential family)
- [ ] How does sklearn's `LogisticRegression` actually train? (default solver `lbfgs`, a quasi-Newton method that approximates the Hessian cheaply)
- [ ] What does the regularization parameter `C` in sklearn's `LogisticRegression` do? (inverse of the regularization strength)

---

## 8. Link to code

Logistic regression from scratch (about 30 minutes):

```python
import numpy as np

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def logistic_gd(X, y, alpha=0.1, iters=5000):
    """X: (m, n+1) with a column of ones; y: (m,) of 0/1"""
    theta = np.zeros(X.shape[1])
    for _ in range(iters):
        h = sigmoid(X @ theta)
        theta += alpha * X.T @ (y - h) / len(y)   # gradient ascent (averaged)
    return theta

def logistic_newton(X, y, iters=10):
    theta = np.zeros(X.shape[1])
    for _ in range(iters):
        h = sigmoid(X @ theta)
        grad = X.T @ (y - h)
        H = -(X.T * (h * (1 - h))) @ X     # Hessian of the log-likelihood
        theta -= np.linalg.solve(H, grad)
    return theta
```

Check that both reach (almost) the same $\theta$, and that Newton gets there in about 10 steps vs thousands for gradient ascent. Compare with `sklearn.linear_model.LogisticRegression(penalty=None)`.

- **Zoomcamp module 3** (classification, customer churn) is where sklearn first appears: it uses `LogisticRegression` from sklearn instead of writing it from scratch → link my module 3 homework notebook here when done.

---

**Next:** Lecture 8: data splits, models and cross-validation (skipping Lectures 4–7 for now, per my plan).
