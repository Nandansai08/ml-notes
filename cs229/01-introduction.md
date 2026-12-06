# CS229 Lecture 1: Introduction and Basic Concepts

**Course:** Stanford CS229 Machine Learning (Andrew Ng, Autumn 2018)
**Video:** [Lecture 1 on YouTube](https://www.youtube.com/watch?v=jGwO_UgTS7I&list=PLoROMvodv4rMiGQp3WXShtMGgzqpfVfbU) (about 1h15m)
**Official materials:** [Autumn 2018 syllabus and class notes](https://cs229.stanford.edu/syllabus-autumn2018.html)
**Date watched:** 2026-12-01

---

## 1. The idea in 3 lines

Machine learning means getting computers to **learn from data** instead of being explicitly programmed for every case.
The course covers 5 big areas: **supervised learning, ML strategy, deep learning, unsupervised learning, reinforcement learning**.
Lecture 1 is the map; the actual math starts in Lecture 2.

---

## 2. What is machine learning? Two definitions

**Arthur Samuel (1959):**
> The field of study that gives computers the ability to learn without being explicitly programmed.

His checkers program played thousands of games against itself, learned which positions led to wins, and became a better player than Samuel himself.

**Tom Mitchell (1998)**, the more formal version:
> A program learns from experience **E** with respect to task **T** and performance measure **P** if its performance on T, as measured by P, improves with E.

| | Checkers example |
|---|---|
| **T** (task) | Playing checkers |
| **E** (experience) | Games played against itself |
| **P** (performance) | Win rate against new opponents |

**Self-check:** apply E/T/P to a spam filter.
T = classify emails as spam or not. E = emails labelled by users. P = % of emails classified correctly.

---

## 3. Supervised learning

You're given a dataset with the **"right answers"** (labels) and learn a mapping from inputs $x$ to outputs $y$.

Training set: $\{(x^{(i)}, y^{(i)})\}_{i=1}^{n}$, where $x^{(i)}$ is the input (features) of example $i$ and $y^{(i)}$ is its label.

Goal: learn a function (a **hypothesis**) $h: x \mapsto y$ that predicts $y$ well for **new** $x$ it hasn't seen.

### 3a. Regression: $y$ is continuous

- **Example: housing prices.** $x$ = size in square feet, $y$ = price.
- You can fit a straight line or a curve through the data points, then read off the price for a new house size.
- Output can be any real number, so it's regression.

### 3b. Classification: $y$ is discrete

- **Example: breast tumour.** $x$ = tumour size, $y \in \{0, 1\}$ (benign / malignant).
- Only a small set of possible outputs, so it's classification.
- **More features:** with $x = (\text{tumour size}, \text{age})$, the data becomes points in 2D, and the algorithm learns a **decision boundary** that separates the two classes.
- Real problems use many features (cell thickness, cell shape uniformity, ...). Andrew mentions that some algorithms (**support vector machines**, covered later) can even work with an **infinite** number of features through a math trick (kernels).

### 3c. Example: self-driving

- An early self-driving car learned to steer by watching a human drive.
- $x$ = camera image of the road, $y$ = steering direction chosen by the human.
- This is supervised learning: the human's steering is the "right answer" for each image.

### Regression vs classification

| | Regression | Classification |
|---|---|---|
| Output $y$ | Continuous number | Discrete category |
| Example | House price | Tumour benign/malignant |
| Possible outputs | Infinitely many | A few classes |

**Gotcha:** the type of the *output* decides which one it is, not the input. Predicting a temperature tomorrow is regression; predicting "rain / no rain" is classification, even with the same input data.

---

## 4. Machine learning strategy

- Knowing the algorithms isn't enough. You need to know **how to apply them** and **what to try next** when a model doesn't work.
- Good ML engineers debug systematically (collect more data? more features? a different model?) instead of guessing.
- Andrew emphasises this as something that separates strong practitioners from people who only know the theory. Covered in more depth later in the course.

**My note:** this is exactly what GSoC mentors look for: someone who can diagnose why an ML system behaves badly, not only call `.fit()`.

---

## 5. Deep learning

- A subset of machine learning using **neural networks** with many layers.
- Behind most recent progress (vision, speech, language).
- CS229 covers the basics; Stanford's CS230 goes deeper.

---

## 6. Unsupervised learning

You get data **without labels** and the algorithm finds **structure** on its own.

Given $\{x^{(1)}, x^{(2)}, \dots, x^{(n)}\}$ with **no** $y$.

Examples:
- **Clustering:** group similar points, e.g. grouping news articles about the same story, market segmentation, grouping genes with similar expression patterns.
- **Cocktail party problem:** two people talk at once and two microphones record mixtures of both voices. An algorithm (ICA, independent component analysis) separates the two voices without being told what each person said.

| | Supervised | Unsupervised |
|---|---|---|
| Data | $(x, y)$ pairs | Only $x$ |
| Goal | Predict $y$ for new $x$ | Find structure in $x$ |
| Example | Spam detection | Customer segmentation |

---

## 7. Reinforcement learning

- An **agent** takes actions in an environment and gets a **reward** signal (good or bad), but is never told the "correct" action.
- Like training a dog: reward good behaviour, discourage bad behaviour, and it figures out what to do.
- Example from the lecture: an **autonomous helicopter** learning to fly (even fly upside down) through trial, error and reward.
- The hard part: rewards can be **delayed**. Which of the many earlier actions caused the crash? (This is called the *credit assignment problem*.)

---

## 8. The three types side by side

| Type | What you get | What you learn | Example |
|---|---|---|---|
| Supervised | Inputs + correct outputs | Mapping $x \to y$ | House prices, tumour classification |
| Unsupervised | Inputs only | Hidden structure | Clustering, cocktail party |
| Reinforcement | Rewards for actions | A policy (what action to take in each state) | Helicopter control, game playing |

---

## 9. Course logistics worth remembering

- **Prerequisites:** basic probability and statistics, linear algebra (matrices, vectors), and programming (Python / NumPy in this edition).
- Review sessions on Fridays cover these if you're rusty → the [CS229 linear algebra review](https://cs229.stanford.edu/section/cs229-linalg.pdf) and [probability review](https://cs229.stanford.edu/section/cs229-prob.pdf) PDFs are worth skimming before Lecture 2.

---

## 10. Questions / to look up

- [ ] How exactly do SVMs handle infinite features? (Kernels: Lecture 6–7)
- [ ] How does ICA separate the voices mathematically? (later lecture on unsupervised learning)
- [ ] Skim the linear algebra review PDF before Lecture 2

---

## 11. Links to code

- Zoomcamp module 1 (intro to ML) covers the same supervised learning framing, plus the NumPy and Pandas basics used in later modules.

---

**Next:** Lecture 2: supervised learning setup, linear regression, gradient descent.
