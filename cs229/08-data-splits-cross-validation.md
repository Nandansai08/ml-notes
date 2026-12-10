# CS229 Lecture 8: Data Splits, Models and Cross-Validation

**Course:** Stanford CS229 Machine Learning (Andrew Ng, Autumn 2018)
**Video:** [Lecture 8 on YouTube](https://www.youtube.com/playlist?list=PLoROMvodv4rMiGQp3WXShtMGgzqpfVfbU)
**Official notes:** [Regularization and model selection notes (Autumn 2018)](https://cs229.stanford.edu/syllabus-autumn2018.html)
**Date watched:** 2026-12-10

---

## 1. The idea in 3 lines

A model can fail in two opposite ways: too simple (**high bias**, underfits) or too flexible (**high variance**, overfits).
**Regularization** fights overfitting by penalising large $\theta$, and it's exactly what you get from a **Bayesian prior** on $\theta$ (MAP instead of MLE).
To choose between models (degree, $\lambda$, features), never use training error: hold out a **dev set** or use **cross-validation**, and keep a separate **test set** only for the final report.

---

## 2. Bias and variance

Fitting a polynomial to data that's roughly quadratic:

| Degree 1 (straight line) | Degree 2 | Degree 5+ |
|---|---|---|
| Misses the curve even with lots of data | Just right | Wiggles through every training point |
| **High bias**: underfitting | Good fit | **High variance**: overfitting |
| Train error high, dev error high | Both low | Train error ~0, dev error high |

- **Bias:** the model has a strong preconception (e.g. "it's linear") that's wrong, so more data doesn't fix it.
- **Variance:** the fitted function changes a lot if you resample the training set; it's fitting the noise.
- Diagnosing from errors: train error high → bias problem. Train low but dev much higher → variance problem.

---

## 3. Regularization

Add a penalty on the size of $\theta$ so the model can't use huge weights to chase noise.

### Linear regression (ridge / L2)

```math
\min_\theta \; \frac{1}{2} \sum_{i=1}^{m} \left( y^{(i)} - \theta^T x^{(i)} \right)^2 + \frac{\lambda}{2} \lVert \theta \rVert^2
```

- $\lambda = 0$ → ordinary least squares (can overfit).
- $\lambda$ huge → $\theta \approx 0$ (underfits).
- $\lambda$ in between → smooth fit. **$\lambda$ trades variance for bias.**

### Closed form (derivation)

In matrix form the cost is $\frac{1}{2}\lVert X\theta - y \rVert^2 + \frac{\lambda}{2}\theta^T\theta$. Set the gradient to zero:

```math
\begin{aligned}
\nabla_\theta &= X^T (X\theta - y) + \lambda \theta = 0 \\
(X^T X + \lambda I)\,\theta &= X^T y \\
\theta &= (X^T X + \lambda I)^{-1} X^T y
\end{aligned}
```

Bonus: $X^T X + \lambda I$ is **always invertible** for $\lambda > 0$, even when $X^T X$ isn't (e.g. more features than examples). (In practice the intercept $\theta_0$ is usually not penalised.)

### Logistic regression

```math
\max_\theta \; \sum_{i=1}^{m} \log p(y^{(i)} \mid x^{(i)}; \theta) \;-\; \frac{\lambda}{2} \lVert \theta \rVert^2
```

Andrew's point: logistic regression with regularization works well even with **many more features than examples** (e.g. text classification with 10,000 word features and 100 emails). Without it, it overfits badly.

**Side note:** SVMs have a similar effect built in. Minimising $\lVert w \rVert^2$ in the SVM objective is itself a kind of regularization, which is why they don't overfit as much as you'd expect in high dimensions.

---

## 4. Why regularization? The Bayesian view (MLE vs MAP)

### Two schools

| Frequentist | Bayesian |
|---|---|
| $\theta$ is a fixed unknown constant | $\theta$ is a random variable with a **prior** $p(\theta)$ |
| Estimate with **MLE**: $\arg\max_\theta \, p(S \mid \theta)$ | Use the **posterior** $p(\theta \mid S)$ |

### MAP (maximum a posteriori)

By Bayes' rule, $p(\theta \mid S) \propto p(S \mid \theta)\, p(\theta)$, so

```math
\theta_{\text{MAP}} = \arg\max_\theta \; \left( \prod_{i=1}^{m} p(y^{(i)} \mid x^{(i)}; \theta) \right) p(\theta)
```

Compare with MLE: the **only difference is the extra $p(\theta)$ factor**.

### Gaussian prior → L2 regularization

Take the prior $\theta \sim \mathcal{N}(0, \tau^2 I)$, i.e. "I believe the weights are probably small":

```math
\log p(\theta) = -\frac{1}{2\tau^2} \lVert \theta \rVert^2 + \text{const}
```

Taking logs of the MAP objective:

```math
\theta_{\text{MAP}} = \arg\max_\theta \; \sum_{i=1}^{m} \log p(y^{(i)} \mid x^{(i)}; \theta) \;-\; \frac{1}{2\tau^2} \lVert \theta \rVert^2
```

That's exactly the regularized objective with $\lambda = 1/\tau^2$. For linear regression with Gaussian noise of variance $\sigma^2$, multiplying through by $\sigma^2$ gives ridge with **$\lambda = \sigma^2 / \tau^2$**.

**Takeaway:** least squares = MLE with Gaussian noise (Lecture 3). Ridge = MAP with Gaussian noise **plus a Gaussian prior** on $\theta$. A small $\tau$ (strong belief that weights are small) means a large $\lambda$.

---

## 5. Model selection: data splits

**Goal:** pick the polynomial degree, $\lambda$, $\tau$ for LWR, $C$ for SVM, etc.

**Wrong way:** pick whatever has the lowest training error. That always picks the most complex model.

### Hold-out cross-validation (train / dev / test)

1. Split data $S$ into $S_{\text{train}}$, $S_{\text{dev}}$ (a.k.a. validation / hold-out set), $S_{\text{test}}$.
2. Train each candidate model on $S_{\text{train}}$ only.
3. Measure each on $S_{\text{dev}}$, and pick the best.
4. (Optional) Retrain the chosen model on train + dev.
5. Report error on $S_{\text{test}}$, which **was never used for any decision**.

**Gotcha:** if you choose a model based on dev error, dev error is now an **optimistic** estimate. That's why you need a separate test set for an honest number.

### How big should the splits be?

| Dataset size | Typical split |
|---|---|
| Small (hundreds to ~10,000 examples) | 70/30 train/test, or 60/20/20 train/dev/test |
| Huge (e.g. 1,000,000 examples) | Dev and test just need to be big enough to tell models apart, e.g. 10,000 each (1%), and the rest for training |

The dev set should be large enough to detect the difference you care about (e.g. telling 90.0% from 90.1% accuracy needs many examples).

### k-fold cross-validation (small datasets)

Hold-out wastes 30% of the data on validation. When data is scarce:

1. Split $S$ into $k$ equal pieces (typically **$k = 10$**).
2. For each piece $j$: train on the other $k-1$ pieces, test on piece $j$.
3. Average the $k$ errors → estimate for that model.
4. Pick the model with the lowest average, then **retrain it on all of $S$**.

Cost: $k$ times more training. Benefit: every example is used for both training and validation.

### Leave-one-out cross-validation (LOOCV)

k-fold with $k = m$: train on all but one example, test on that one, repeat $m$ times. Only worth it for **very small** datasets (Andrew: maybe ~100 examples or fewer), since it needs $m$ training runs.

---

## 6. Feature selection

With $n$ features, some may be useless and just add variance. Trying all $2^n$ subsets is impossible, so use a greedy search.

### Forward search

1. Start with the empty feature set $\mathcal{F} = \emptyset$.
2. For each feature not in $\mathcal{F}$: train with $\mathcal{F} \cup \{i\}$ and measure dev (or cross-validation) error.
3. Add the single feature that helps most.
4. Repeat until all features are added (or a budget is hit). Keep the best $\mathcal{F}$ seen.

Cost: about $O(n^2)$ model trainings. (**Backward search** is the reverse: start with all features and remove one at a time.)

---

## 7. Things to verify by hand

- [x] Derive the ridge closed form $\theta = (X^T X + \lambda I)^{-1} X^T y$ (done above).
- [ ] Redo the MAP derivation: Gaussian prior → L2 penalty, and get $\lambda = \sigma^2 / \tau^2$ for linear regression.
- [ ] Show $X^T X + \lambda I$ is positive definite (so invertible) for $\lambda > 0$. Hint: $v^T(X^T X + \lambda I)v = \lVert Xv \rVert^2 + \lambda \lVert v \rVert^2$.
- [ ] Count trainings: 10-fold CV over 5 values of $\lambda$, then one final retrain. (Answer: 51.)

---

## 8. Questions / to look up

- [ ] What prior gives **L1 regularization (lasso)**? (Laplace prior.) Why does L1 push weights to exactly zero, so it does feature selection for free?
- [ ] Bias–variance decomposition of the error, formally: Lecture 9 (approximation/estimation error, ERM). Optional, after GSoC applications.
- [ ] How do sklearn's `Ridge(alpha=...)` and `LogisticRegression(C=...)` map to $\lambda$? (`alpha` ≈ $\lambda$, `C` ≈ $1/\lambda$.)
- [ ] When the data has a time order, is random k-fold still OK? (Look up `TimeSeriesSplit`.)

---

## 9. Link to code

Ridge from scratch and model selection with k-fold CV:

```python
import numpy as np

def ridge(X, y, lam):
    """X: (m, n+1) with a column of ones; don't penalise the intercept."""
    I = np.eye(X.shape[1])
    I[0, 0] = 0
    return np.linalg.solve(X.T @ X + lam * I, X.T @ y)

def kfold_rmse(X, y, lam, k=10, seed=0):
    idx = np.random.default_rng(seed).permutation(len(y))
    folds = np.array_split(idx, k)
    errs = []
    for j in range(k):
        val = folds[j]
        train = np.concatenate([folds[i] for i in range(k) if i != j])
        theta = ridge(X[train], y[train], lam)
        errs.append(np.sqrt(np.mean((X[val] @ theta - y[val]) ** 2)))
    return np.mean(errs)

# pick lambda by CV, then retrain on everything
# best = min([0, 0.01, 0.1, 1, 10], key=lambda l: kfold_rmse(X, y, l))
# theta = ridge(X, y, best)
```

Compare with sklearn: `from sklearn.model_selection import cross_val_score, KFold` and `from sklearn.linear_model import Ridge`.

- **Zoomcamp module 2** already did this: the 60/20/20 train/val/test split and regularized linear regression with the `r` parameter in [02-regression-homework.ipynb](../zoomcamp/02-regression-homework.ipynb). That `r` added to the diagonal of $X^T X$ is exactly the $\lambda I$ above.
- **Zoomcamp module 4** (evaluation) uses k-fold CV with `KFold` from sklearn → link that homework here when done.

---

**Next:** Zoomcamp Modules 3–4, then CS229 Lecture 10: decision trees and ensemble methods (before Zoomcamp Module 6). Skipping Lecture 9 (approximation/estimation error, ERM: learning theory) for now; optional, revisit after GSoC applications.
