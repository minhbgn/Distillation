# Deep Read: GRACE (ICML 2026)

**Paper:** Gated Relational Alignment via Confidence-based Distillation for Efficient VLMs
**Authors:** Yanlong Chen, Amirhossein Habibian, Luca Benini, Yawei Li
**arXiv:** https://arxiv.org/abs/2601.22709
**Repo:** https://github.com/ForeverBlue816/GRACE
**Date started:** 2026-08-21
**Detailed technical analysis:** `plans/2_reproduction_plan.md` Section 1

---

## One-Line Summary

Unifies KD + QAT under an Information Bottleneck framework; INT4 student surpasses BF16 baseline via confidence-gated logit KD, relational visual token alignment, and adaptive loss balancing.

## Two Paths

- **Path A (KD only):** BF16 student, distillation via GDKD + RCKA + adaptive IB controller
- **Path B (KD + QAT):** INT4/INT8 student, adds group-wise LSQ to Path A

**Released Qwen3-VL baseline (clarified 2026-10-05):** `GRACE-BF16` is the BF16 SFT checkpoint specified in the [authors' README](../../../reproduction/GRACE/README.md#1-bf16-sft-baseline), not evidence of the KD-only path above. It initializes both our CE-only QAT branch and our GRACE KD+QAT branch.

## Three Components

1. **GDKD** — Decoupled KD (TCKD + NCKD) with confidence gating via teacher entropy. Suppresses noisy supervision from uncertain teacher predictions.
2. **RCKA** — CKA on visual token Gram matrices from penultimate LLM layer. Transfers visual reasoning patterns without needing projection layers (works across different hidden dims).
3. **Adaptive IB Controller** — Dual ascent on Lagrangian relaxation of constrained optimization. Dynamically adjusts β (KD weight) via EMA-smoothed feedback loop.

## Key Results

| Config | Avg Accuracy | vs Baseline |
|--------|:-----------:|:-----------:|
| Qwen2-VL 7B→2B BF16 (KD only) | 69.2% | +5.2% |
| Qwen2-VL 7B→2B INT4 (KD+QAT) | 68.0% | +4.0% |
| Qwen3-VL 8B→2B BF16 (KD only) | 76.7% | +9.4% |

## Prerequisites to Understand

| Concept | Paper | Status | Notes |
|---------|-------|:------:|-------|
| DKD decomposition | Zhao et al., CVPR 2022 | [DONE] | Read notes below |
| CKA / HSIC | Kornblith et al., ICML 2019 | [ ] | |
| LSQ | Esser et al., 2019 | [ ] | |
| Information Bottleneck | Tishby et al., 2000 | [DONE] | Read notes below |

## Observations & Questions

- Key motivations: 
    - Teacher's output signal is not uniformly informative: Some responses are more noisy (high entropy), and more prone to error, which hurts if used as training signal --> Confidence-gated KD part
    - Teacher's attention mechanism is stronger than student's attention mechanism, which logit-based distillation alone can not distill --> Relational Centered Kernel Alignment
- 

## Gaps / Potential Improvements

(Fill in during deep read and codebase study)

## My own notes / understanding of the paper

### <span style="color:yellow"> Information Bottleneck Theorem </span>
<details>

<summary> Click for details </summary>

#### 1. Core intuition

The **Information Bottleneck (IB)** framework asks:

> **What information from the input $X$ should a representation $Z$ keep in order to predict the target $Y$?**

The desired representation $Z$ should:

* **Keep information about $Y$** → retain features useful for prediction.
* **Discard unnecessary information about $X$** → remove noise, redundancy, and irrelevant details.

$$
X \rightarrow Z \rightarrow Y
$$

For image classification:

$$
\text{Raw image }X
\rightarrow
\text{useful features }Z
\rightarrow
\text{Cat / Not Cat }Y
$$

Ideally, $Z$ retains things like **ears, eyes, fur, and shape**, while discarding irrelevant details such as **background, lighting, and noise**.

---

#### 2. Mathematical formulation

IB uses **mutual information** to quantify how much information is shared between variables.

We want:

$$
\boxed{\text{High } I(Z;Y)}
$$

so that $Z$ contains information useful for predicting $Y$.

At the same time, we want:

$$
\boxed{\text{Low } I(Z;X)}
$$

so that $Z$ does not unnecessarily preserve information from the original input.

The IB objective is:

$$
\boxed{
\max I(Z;Y)-\beta I(Z;X)
}
$$

where $\beta$ controls the trade-off:

| $\beta$       | Effect                                           |
| ------------- | ------------------------------------------------ |
| Small $\beta$ | Prioritize prediction; retain more information   |
| Large $\beta$ | Prioritize compression; discard more information |

#### Key idea

$$
\boxed{
\text{Preserve task-relevant information}
-----------------------------------------

\text{Discard irrelevant information}
}
$$

This is why it is called an **Information Bottleneck**: potentially large amounts of information in $X$ must pass through the intermediate representation $Z$.

---

#### 3. Information Bottleneck in DNNs

A DNN can be viewed as:

$$
X \rightarrow Z_1 \rightarrow Z_2 \rightarrow Z_3 \rightarrow \hat{Y}
$$

From the IB perspective, different layers can progressively transform the information:

$$
\text{pixels}
\rightarrow
\text{edges/textures}
\rightarrow
\text{shapes/patterns}
\rightarrow
\text{objects}
\rightarrow
\text{class}
$$

Roughly:

* **Early layers:** low-level information such as edges, textures, and colors.
* **Middle layers:** higher-level patterns, shapes, and objects.
* **Later layers:** features particularly relevant to the prediction task.

Thus, IB provides a way to think about representation learning as:

> **Progressively extracting task-relevant information while discarding irrelevant information.**

---

#### 4. Connection to generalization

Suppose all cat images in the training set happen to have blue backgrounds.

A model could learn the spurious rule:

$$
\text{Blue background} \rightarrow \text{Cat}
$$

instead of learning actual cat-related features.

An IB-inspired representation aims to discard information that is not useful for predicting $Y$:

$$
X
\rightarrow
\boxed{\text{cat-related features}}
\rightarrow
Y
$$

rather than retaining:

$$
X
\rightarrow
\boxed{\text{cat features + background + noise + irrelevant details}}
\rightarrow
Y
$$

Therefore, the IB perspective provides an intuitive explanation for why **removing irrelevant information can improve generalization and robustness**.

---

#### 5. Applying IB to DNNs: Variational Information Bottleneck

Directly calculating mutual information is generally difficult.

A common approach is to introduce a **stochastic bottleneck**:

$$
Z \sim q(z|x)
$$

For example:

$$
Z=\mu(X)+\sigma(X)\epsilon,
\qquad
\epsilon\sim\mathcal N(0,I)
$$

Instead of deterministically producing one representation, the encoder produces a **distribution over possible representations**.

The model then optimizes an objective of the form:

$$
\boxed{
\mathcal L
==========

\mathcal L_{\text{prediction}}
+
\beta D_{KL}(q(z|x)|p(z))
}
$$

where:

#### Prediction loss

$$
\mathcal L_{\text{prediction}}
$$

encourages $Z$ to retain information useful for predicting $Y$.

#### KL divergence term

$$
D_{KL}(q(z|x)|p(z))
$$

encourages $Z$ to avoid encoding too much input-specific information.

A common choice is:

$$
p(z)=\mathcal N(0,I)
$$

The KL term therefore acts as the **compression/bottleneck pressure**.

---

#### 6. Why $p(z)$, not $p(x)$?

The theoretical IB objective contains:

$$
I(X;Z)
======

\mathbb E_{p(x)}
\left[
D_{KL}(p(z|x)|p(z))
\right]
$$

Therefore, the KL divergence naturally compares two distributions **over $Z$**:

$$
p(z|x)
\quad\text{vs.}\quad
p(z)
$$

It would not make sense to calculate:

$$
D_{KL}(p(z|x)|p(x))
$$

because $p(z|x)$ is a distribution over $Z$, while $p(x)$ is a distribution over $X$.

#### Intuition

$$
p(z|x)
$$

asks:

> "What does $Z$ look like when I know this particular input $X=x$?"

while

$$
p(z)
$$

asks:

> "What does $Z$ generally look like across all inputs?"

Thus:

$$
D_{KL}(p(z|x)|p(z))
$$

measures how much knowing $X=x$ changes our information about $Z$.

Averaging this over $X$ gives:

$$
\boxed{
I(X;Z)
======

\mathbb E_{p(x)}
[D_{KL}(p(z|x)|p(z))]
}
$$

---

#### 7. Why is $p(z)$ usually replaced by a simple prior?

The true marginal distribution

$$
p(z)=\int p(z|x)p(x),dx
$$

can be difficult to calculate.

Therefore, **Variational Information Bottleneck (VIB)** introduces a tractable approximation/prior $r(z)$, often:

$$
r(z)=\mathcal N(0,I)
$$

and uses:

$$
\boxed{
D_{KL}(q(z|x)|r(z))
}
$$

as a tractable surrogate for the information bottleneck term.

The conceptual progression is:

$$
\boxed{
I(X;Z)
\rightarrow
D_{KL}(q(z|x)|q(z))
\rightarrow
D_{KL}(q(z|x)|r(z))
}
$$

---

#### 8. Connection to model compression

IB is closely related to the idea of compression:

> **Find the smallest amount of information in the representation that is sufficient for the task.**

Conceptually:

$$
\text{Large representation}
===========================

\text{useful information}
+
\text{redundant information}
$$

IB tries to obtain:

$$
\boxed{
\text{Representation}
\approx
\text{task-relevant information only}
}
$$

However:

> **IB is not the same thing as model compression.**

IB primarily concerns **information contained in representations**, whereas techniques such as pruning and quantization primarily reduce **parameters, memory, or computation**.

---

#### 9. Key takeaway

The entire idea can be summarized as:

$$
\boxed{
\textbf{Keep what helps predict }Y
\quad+\quad
\textbf{discard what is unnecessary from }X
}
$$

or mathematically:

$$
\boxed{
\max I(Z;Y)-\beta I(Z;X)
}
$$

For DNNs:

$$
\boxed{
X
\rightarrow
\underbrace{Z}_{\text{compressed, task-relevant representation}}
\rightarrow
Y
}
$$

**One-sentence memory aid:**

> **Information Bottleneck says that a good representation should contain as much information about the task as necessary, but as little unnecessary information about the original input as possible.**
</details>


### <span style="color:yellow"> Fanos Inequality

<details>
<summary> Click for details </summary>

#### 1. The basic setup

Suppose we want to predict a random variable $Y$ from an observation $X$.

For example:

- $X$ = an image
- $Y$ = the class label
- $\hat{Y}=f(X)$ = our model's prediction

Define the classification error probability as

$$
P_e = P(\hat{Y} \neq Y).
$$

Fano's inequality gives a **lower bound** on this error:

$$
H(Y|X) \leq h(P_e) + P_e\log(|\mathcal{Y}|-1)
$$

where:

- $H(Y|X)$ = **conditional entropy** of $Y$ given $X$
- $P_e$ = probability of prediction error
- $|\mathcal{Y}|$ = number of possible classes
- $h(P_e)$ = binary entropy

A commonly used rearranged version is

$$
P_e \geq \frac{H(Y|X)-1}{\log|\mathcal{Y}|}
$$

for discrete $Y$.

This version makes the intuition particularly clear.


#### 2. Why does entropy appear?

Think of entropy as **uncertainty**.

Suppose $Y$ can be one of four classes.

#### Case A: Very low entropy

Suppose:

$$
P(Y=A)=0.99,
$$

and

$$
P(Y=B)=P(Y=C)=P(Y=D)=0.0033.
$$

There isn't much uncertainty about $Y$.

Even if you know nothing about $X$, you can simply predict $A$, and you'll be correct almost all the time.

So:

$$
\text{low uncertainty} \rightarrow \text{potentially low error}
$$

#### Case B: High entropy

Now suppose:

$$
P(Y=A)=P(Y=B)=P(Y=C)=P(Y=D)=0.25.
$$

Now $Y$ has high entropy:

$$
H(Y)=2\text{ bits}.
$$

If $X$ gives you no useful information about $Y$, then you're essentially guessing among four equally likely classes.

Your best possible error rate is

$$
P_e=0.75.
$$

So:

$$
\boxed{
\text{more uncertainty about }Y
\quad\Rightarrow\quad
\text{harder to predict }Y
}
$$

This is the basic intuition behind Fano's inequality.


#### 3. An important detail: $H(Y|X)$, not $H(Y)$

Fano's inequality is fundamentally about

$$
H(Y|X)
$$

rather than simply $H(Y)$.

Why?

Because we're trying to predict $Y$ **using $X$**.

For example, suppose

$$
H(Y)=10\text{ bits}.
$$

That sounds like a lot of uncertainty.

But imagine $X$ completely determines $Y$:

$$
Y=f(X).
$$

Then once we see $X$, there is no uncertainty left:

$$
H(Y|X)=0.
$$

Consequently, perfect prediction is possible:

$$
P_e=0.
$$

So **high $H(Y)$ alone does not necessarily imply high prediction error**.

What matters is how much uncertainty remains **after observing $X$**.


#### 6. What does "higher entropy $\rightarrow$ higher lower bound on error" actually mean?

Suppose we have two representations $X_1$ and $X_2$.

If

$$
H(Y|X_1)>H(Y|X_2),
$$

then $X_1$ leaves more uncertainty about $Y$.

Fano tells us that this implies a larger lower bound on the achievable error:

$$
\boxed{
H(Y|X)\uparrow
\quad\Rightarrow\quad
P_e^{\text{lower bound}}\uparrow
}
$$

Importantly, we're **not saying**

$$
H(Y|X)\uparrow
\quad\Rightarrow\quad
P_e\text{ necessarily increases}.
$$

We're saying:

> **As the remaining uncertainty increases, the minimum error that any predictor could theoretically achieve also becomes larger.**

That's what the phrase **"elevated lower bound on error probability"** means.


#### 7. Connection to Information Bottleneck / DNNs

This is especially relevant to the Information Bottleneck framework.

In Information Bottleneck, we often have

$$
X\rightarrow Z\rightarrow Y
$$

where:

- $X$ = input
- $Z$ = learned representation
- $Y$ = target

We want $Z$ to:

1. retain information useful for predicting $Y$
2. discard irrelevant information from $X$

The relevant quantity for prediction is

$$
H(Y|Z).
$$

Since

$$
H(Y|Z)=H(Y)-I(Z;Y),
$$

we see that

$$
I(Z;Y)\uparrow
\quad\Rightarrow\quad
H(Y|Z)\downarrow.
$$

And therefore, through Fano's inequality,

$$
I(Z;Y)\uparrow
\quad\Rightarrow\quad
\text{potentially lower classification error}.
$$

Conversely,

$$
I(Z;Y)\downarrow
\quad\Rightarrow\quad
H(Y|Z)\uparrow
\quad\Rightarrow\quad
\text{higher unavoidable error bound}.
$$

This is one of the theoretical reasons why **discarding too much information about $Y$** during compression of a representation can eventually hurt predictive performance.

</details>

### <span style="color:yellow"> Decoupled Knowledge Distillation </span>

<details>
<summary> Click for details </summary>

The main idea behind **Decoupled Knowledge Distillation (DKD)** is to split the teacher's knowledge into two different components:

1. **Target Class Knowledge Distillation (TCKD)** — how confident the teacher is in the correct token.
2. **Non-target Class Knowledge Distillation (NCKD)** — how the teacher distributes probability among all the incorrect tokens.

Both components use **KL divergence**, denoted by $D_{\mathrm{KL}}$, to measure how different the student's probability distribution is from the teacher's.

---

#### <span style="color:yellow"> KL Divergence </span>

For two probability distributions $P$ and $Q$,

$$
D_{\mathrm{KL}}(P \parallel Q)
=
\sum_j P(j)\log\frac{P(j)}{Q(j)}
$$

In knowledge distillation:

- $P$ represents the **teacher's probability distribution**.
- $Q$ represents the **student's probability distribution**.

Therefore,

$$
D_{\mathrm{KL}}(P_T \parallel P_S)
$$

can roughly be interpreted as:

> **How different is the student's probability distribution from the teacher's probability distribution?**

If the student exactly matches the teacher,

$$
P_S = P_T
$$

then

$$
D_{\mathrm{KL}}(P_T \parallel P_S)=0.
$$

The larger the disagreement between the teacher and student distributions, the larger the KL divergence and therefore the larger the distillation loss.

---

#### <span style="color:yellow"> Target Class Knowledge Distillation (TCKD) </span>

TCKD focuses only on the probability assigned to the **correct ground-truth token**.

Suppose the correct token is $y$.

The teacher assigns probability

$$
P_T^t = P_T(y)
$$

while the student assigns probability

$$
P_S^t = P_S(y).
$$

Instead of considering the entire vocabulary, TCKD collapses the vocabulary into only **two categories**:

$$
[\text{correct token},\ \text{all incorrect tokens}]
$$

Therefore, the teacher distribution becomes

$$
[P_T^t,\ 1-P_T^t]
$$

and the student distribution becomes

$$
[P_S^t,\ 1-P_S^t].
$$

TCKD is then defined as

$$
L_{\mathrm{TCKD}}
=
D_{\mathrm{KL}}
\left(
[P_T^t,1-P_T^t]
\parallel
[P_S^t,1-P_S^t]
\right).
$$

In simple terms, TCKD asks:

> **Does the student have approximately the same confidence as the teacher in the correct token?**

---

#### <span style="color:yellow"> TCKD Example </span>

Suppose the correct token is `"cat"`.

The teacher predicts

$$
P_T(\text{cat})=0.8
$$

while the student predicts

$$
P_S(\text{cat})=0.6.
$$

TCKD converts these into binary distributions:

$$
\text{Teacher}: [0.8,0.2]
$$

$$
\text{Student}: [0.6,0.4].
$$

The TCKD loss is therefore

$$
L_{\mathrm{TCKD}}
=
D_{\mathrm{KL}}
([0.8,0.2]\parallel[0.6,0.4]).
$$

Importantly, TCKD does **not** care how the remaining probability is distributed among incorrect tokens.

For example, it does not distinguish between probabilities assigned to `"dog"`, `"tiger"`, `"car"`, etc.

It only cares about:

$$
\boxed{\text{Correct token probability vs. everything else}}
$$

---

#### <span style="color:yellow"> Non-target Class Knowledge Distillation (NCKD) </span>

NCKD focuses on the probability distribution among the **incorrect tokens**.

Suppose the vocabulary is

$$
\{\text{cat},\text{dog},\text{tiger},\text{car}\}
$$

and `"cat"` is the correct token.

Suppose the teacher predicts

$$
P_T =
[0.80,\ 0.10,\ 0.08,\ 0.02].
$$

TCKD only sees

$$
[0.80,\ 0.20].
$$

However, there is additional information hidden inside the remaining $0.20$ probability:

- `"dog"`: $0.10$
- `"tiger"`: $0.08$
- `"car"`: $0.02$

This tells us that the teacher considers `"dog"` and `"tiger"` much more plausible alternatives than `"car"`.

This information about the **relative probabilities of incorrect answers** is often called **dark knowledge**.

---

#### <span style="color:yellow"> Why NCKD Renormalizes the Non-target Distribution </span>

The probabilities of the incorrect tokens do not normally sum to $1$.

In the previous example,

$$
0.10+0.08+0.02=0.20.
$$

NCKD wants to construct a probability distribution containing **only the incorrect tokens**.

Therefore, it renormalizes their probabilities by dividing each probability by the total non-target probability.

For the teacher,

$$
\hat P_T^{nt}
=
\left[
\frac{0.10}{0.20},
\frac{0.08}{0.20},
\frac{0.02}{0.20}
\right].
$$

Thus,

$$
\hat P_T^{nt}
=
[0.5,0.4,0.1].
$$

Now the probabilities sum to $1$:

$$
0.5+0.4+0.1=1.
$$

Suppose the student's incorrect-token probabilities are

$$
[0.08,0.20,0.12].
$$

Their total probability is

$$
0.08+0.20+0.12=0.40.
$$

After renormalization,

$$
\hat P_S^{nt}
=
\left[
\frac{0.08}{0.40},
\frac{0.20}{0.40},
\frac{0.12}{0.40}
\right]
=
[0.2,0.5,0.3].
$$

NCKD then compares the two distributions:

$$
L_{\mathrm{NCKD}}
=
D_{\mathrm{KL}}
(
\hat P_T^{nt}
\parallel
\hat P_S^{nt}
).
$$

In this example,

$$
L_{\mathrm{NCKD}}
=
D_{\mathrm{KL}}
(
[0.5,0.4,0.1]
\parallel
[0.2,0.5,0.3]
).
$$

Therefore, NCKD asks:

> **Ignoring the correct token, does the student distribute probability among the incorrect tokens in a similar way to the teacher?**

---

#### <span style="color:yellow"> Why Separate TCKD and NCKD? </span>

Consider the following teacher distribution:

| Token | Probability |
|---|---:|
| cat | $0.80$ |
| dog | $0.10$ |
| tiger | $0.08$ |
| car | $0.02$ |

Now suppose the student predicts:

| Token | Probability |
|---|---:|
| cat | $0.80$ |
| dog | $0.02$ |
| tiger | $0.03$ |
| car | $0.15$ |

Both the teacher and student assign

$$
P(\text{cat})=0.80.
$$

Therefore, their TCKD distributions are identical:

$$
[0.8,0.2].
$$

Hence,

$$
L_{\mathrm{TCKD}}=0.
$$

From the perspective of TCKD, the student has perfectly matched the teacher.

However, their beliefs about the **incorrect tokens** are very different.

The teacher believes approximately

$$
\text{dog} > \text{tiger} \gg \text{car},
$$

while the student believes

$$
\text{car} \gg \text{tiger} > \text{dog}.
$$

Therefore, the NCKD loss will be large.

This demonstrates that TCKD and NCKD transfer **different kinds of knowledge**.

---

#### <span style="color:yellow"> Combining TCKD and NCKD </span>

The GRACE paper combines the two losses using

$$
L_{\mathrm{DKD}}^{(i)}
=
\alpha L_{\mathrm{TCKD}}^{(i)}
+
\beta_{\mathrm{dkd}}L_{\mathrm{NCKD}}^{(i)}.
$$

Here:

- $i$ represents the current token position.
- $\alpha$ controls the importance of TCKD.
- $\beta_{\mathrm{dkd}}$ controls the importance of NCKD.

Therefore, we can roughly interpret DKD as

$$
\boxed{
\text{DKD}
=
\alpha
(\text{match confidence in correct token})
+
\beta_{\mathrm{dkd}}
(\text{match relationships among incorrect tokens})
}
$$

TCKD teaches the student:

> **"How confident should I be in the correct answer?"**

while NCKD teaches the student:

> **"If the correct answer were not available, which alternative answers are more plausible than others?"**

---

#### <span style="color:yellow"> Simple Intuition </span>

Suppose the correct token is `"cat"`.

The teacher might say:

> **TCKD:** "I am 80% confident that the answer is `cat`."

At the same time, the teacher might say:

> **NCKD:** "Among the remaining possibilities, `dog` and `tiger` are reasonable alternatives, while `car` is very unlikely."

The student is trained to imitate **both pieces of information**.

For an LLM, `"cat"`, `"dog"`, `"tiger"`, and `"car"` are simply replaced by the thousands of possible **next tokens in the vocabulary**.

Therefore:

- **TCKD** transfers the teacher's confidence in the ground-truth next token.
- **NCKD** transfers the teacher's richer knowledge about the relationships between all other possible next tokens.

</details>

### TBC
