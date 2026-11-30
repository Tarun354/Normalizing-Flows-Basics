# Normalizing Flows Basics

Just a couple of simple PyTorch notebooks I put together while learning the basics of **Normalizing Flows**.

The main idea I wanted to test out here is how a Normalizing Flow takes a simple distribution (like a standard Gaussian) and warps it into a more complex distribution using invertible functions.

## The Math (How I Understand It)

### 1. Change of Variables
A normalizing flow learns an invertible function $f$ that maps a simple latent variable $z \sim p_Z(z)$ (usually a standard normal $\mathcal{N}(0, I)$) to our data $x = f(z)$.

Using the **change of variables** formula, we can calculate the exact probability density of $x$:

$$
p_X(x) = p_Z\big(f^{-1}(x)\big) \left\vert{} \det \frac{\partial f^{-1}(x)}{\partial x} \right\vert{}
$$

When training in PyTorch, it's much easier to work with logs and minimize the negative log-likelihood:

$$
\log p_X(x) = \log p_Z(z) + \log \left\vert{} \det \frac{\partial z}{\partial x} \right\vert{}
$$

* $\log p_Z(z)$: How likely the mapped point $z = f^{-1}(x)$ is under the simple base Gaussian.
* $\log \left\vert{} \det \frac{\partial z}{\partial x} \right\vert{}$: The log-determinant of the Jacobian, which tracks how much the function stretches or squishes space.

By stacking a few of these invertible layers together ($f = f_K \circ \dots \circ f_1$), the model can learn pretty complex shapes while keeping the math doable.

### 2. Connection to Bayes' Theorem
In Bayesian stats, **Bayes' theorem** is:

$$
p(z \mid x) = \frac{p(x \mid z)\, p(z)}{p(x)}
$$

Normalizing Flows tie into this in two cool ways:

* **Better Posteriors:** Usually, the true posterior $p(z \mid x)$ is too hard to compute directly because the evidence $p(x)$ involves an impossible integral. In Variational Inference, people normally approximate it with a simple Gaussian. With Normalizing Flows, we can pass that simple Gaussian through invertible layers to get a much more flexible posterior.
* **Exact Likelihoods:** Unlike GANs (no explicit density) or VAEs (which only approximate $p(x)$), Normalizing Flows let us compute the **exact likelihood** $p(x)$ straight from the change-of-variables formula.

## What's in Here

1. **`01_1d_affine_flow.ipynb`**
   * A super basic 1D example to see the change-of-variables math in action.
   * Just learns a scale and shift to turn a standard normal into a target Gaussian.

2. **`02_2d_realnvp_moons.ipynb`**
   * A 2D example using **RealNVP** (alternating affine coupling layers).
   * Takes a 2D standard normal and shapes it into the non-linear **two moons** dataset.

## Setup

You just need Python 3 and a few standard libraries:

```bash
pip install torch matplotlib scikit-learn
```

## How to Run

Open either `.ipynb` file in Jupyter Notebook or Google Colab and run all the cells to train the models and see the plots.