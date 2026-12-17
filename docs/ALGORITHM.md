# Action probabilities and policy gradients

**A and B draw exactly the same kind of action.** A scores every proposal and the unordered set of selected positions. B scores the selected positions and their committed tokens. C changes how positions are sampled.

Read `rollout.generate_completions()`, `policy/sampling.py`, `training/policy_gradient.py` and `policy/estimators.py` alongside these equations.

## One denoising step

In state $s$, let $I$ index the $m$ remaining MASK positions of the current block. Each position $i$ has its own Top-K non-MASK vocabulary IDs. During replay, those IDs stay fixed. For supported logits $z_i(v)$, candidate index $v$ and temperatures $T$ and $T_s$,

$$
q_i(v) = \operatorname{softmax}(z_i/T)_v,
\qquad r_i(v) \propto q_i(v)^{1/T_s}.
$$

`token_logp_and_rates()` subtracts a common detached maximum from log rates for numerical stability. The resulting common factor cancels in the Plackett–Luce (PL) distribution.

`sample_action()` draws each $Y_i$ independently from $q_i$ and ranks $\log r_i(Y_i)$ plus independent Gumbel noise. The first $k$ positions in order $o=(o_1,\ldots,o_k)$ have probability

$$
P(o\mid s,Y)=\prod_{a=1}^k
\frac{r_{o_a}(Y_{o_a})}
{\sum_{j\in I\setminus\{o_1,\ldots,o_{a-1}\}}r_j(Y_j)}.
$$

Only the set $U=\{o_1,\ldots,o_k\}$ and tokens $Y_U$ enter the next state. With $m=32$ and $k=2$, the next state has $m=30$. Proposals at the other 30 positions are discarded and redrawn at the next step.

## Arm A · sum over order

`ordered_selection_logp()` implements one PL order. `selection_order_marginalized_logp()` adds the order probabilities before taking their logarithm. For two chosen positions there are two possible orders.

$$
P_A(Y,U\mid s)=
\left[\prod_{i\in I}q_i(Y_i)\right]
\sum_{o\in\operatorname{Perm}(U)}P(o\mid s,Y).
$$

`latent_logp()` keeps the sampled order as an additional diagnostic reference.

## Arm B · integrate out discarded proposals

`retained_logp()` evaluates the log of $P_B(U,Y_U\mid s)$ without enumerating the $K^{m-k}$ possibilities for $Y_{I\setminus U}$. To derive the integral, condition on $Y$ and associate independent exponential random variables $X_i\sim\operatorname{Exp}(r_i(Y_i))$ with the positions. Sorting these variables from smallest to largest gives the same PL order.

**The integration variable $t$ represents the maximum of the selected variables.** The set $U$ wins exactly when every outside variable exceeds that maximum, up to ties of probability zero. For $r_i=r_i(Y_i)$ on $U$, the density of $\max_{i\in U} X_i$ is

$$
f_U(t)=\frac{d}{dt}\prod_{i\in U}(1-e^{-r_i t})
=\sum_{i\in U}r_i e^{-r_i t}
\prod_{\ell\in U\setminus\{i\}}(1-e^{-r_\ell t}).
$$

For each outside position $j$, average the probability of exceeding $t$ over **all** its possible proposals. Independence gives the product

$$
P_B(U,Y_U\mid s)=
\left[\prod_{i\in U}q_i(Y_i)\right]
\int_0^\infty f_U(t)
\prod_{j\in I\setminus U}\left[\sum_v q_j(v)e^{-r_j(v)t}\right]\,dt.
$$

For $U=\{7,19\}$, $Y_7=3$ and $Y_{19}=0$, `retained_token_logp` equals $\log q_7(3)+\log q_{19}(0)$. The integral still depends on the other positions through both $q_j$ and $r_j$. Dropping their contributions would change the gradient.

### From the integral to code

- `_quad(nodes)` maps Gauss–Legendre nodes and weights from $[-1,1]$ to $(0,1)$ via $u=(x+1)/2$ and $w=w_x/2$. These nodes are deterministic.
- `scale` is the detached minimum selected rate, bounded below by $10^{-150}$. For $c=\text{scale}$, each node supplies $t=u/[(1-u)c]$ and $dt/du=1/[c(1-u)^2]$. The selected proposal probabilities affect $t$ through $c$. Any positive $c$ gives the same exact integral.
- `logdens` is $\log f_U(t)$. `logout` sums the log survival factors over discarded positions. On CPU the code batches those positions when the FP64 array of shape $[m-k,K,\text{nodes}]$ fits in 8 MiB, otherwise it loops over positions. Each state retains its own convergence checks.
- `torch.logsumexp` combines the log weights, log Jacobian, `logdens` and `logout`. Adding `retained_token_logp` gives the action log probability.

`_adaptive_quadrature()` doubles the node count and checks successive log probabilities and scores. Acceptance requires the log probability tolerance **and** either the absolute or relative score tolerance. If the cap is reached, `rescue()` uses $x=\log t$, tail bounds, successive refinements and an expanded-window check. The bounds apply to truncation in real arithmetic. Interior convergence is empirical. Failed recovery aborts the update.

## Arm C and the all-selected case

C uses $r_i\propto (\max_v q_i(v))^{1/T_s}$, independently of $Y_i$. The discarded proposal probabilities sum to one. `retained_logp()` multiplies the selected token probabilities by the finite sum of PL order probabilities. Use C as a comparison of sampling policies.

For **either** sampler, when $k=m$ the selected set is certain. Then

$$
\log P(U,Y_U\mid s)=\sum_{i\in I}\log q_i(Y_i),\qquad
\frac{\partial \log P}{\partial z_i(v)}=\frac{\mathbf{1}\{v=Y_i\}-q_i(v)}{T}.
$$

The inner `if not O` returns this token term directly and avoids an empty outside reduction. The outer `len(order) == len(y)` in `score_gradient()` bypasses adaptive refinement. Removing only the outer check would still give the inner formula but would compute its gradient repeatedly and could invoke an inapplicable rescue at a low cap. With the Countdown settings this case occurs once per block.

## RLOO, replay and synchronization

For a question with $G$ complete answers and terminal rewards $R_g$, the advantage is

$$
A_g=R_g-\frac{1}{G-1}\sum_{h\ne g}R_h.
$$

For $N$ total answers in the update, the loss gradient accumulated by `accumulate_grads()` is

$$
-\frac{1}{N}\sum_g A_g\sum_d\nabla_\theta\log P_\theta(a_{g,d}\mid s_{g,d}).
$$

Here $d$ indexes denoising steps. With one question $N=G$. The denominator includes zero advantages. Each rank uses the global rewards for RLOO, replays its saved states in batches and checks current log probabilities on the frozen support. `score_gradient()` uses a separate CPU FP64 leaf to obtain $\nabla_z\log P$. A single backward per batch propagates the scores weighted by $-A_g/N$ through the live LoRA graph. Ranks sum locally accumulated gradients once. No second division by world size is needed.

By default an exactly zero coefficient skips its replay. An empty local contribution supplies explicit zero gradients. One AdamW step still follows the full update, even if every advantage vanishes. Previous optimizer moments can still move the parameters. There is no reward standardization, clipping, weight decay or learning-rate schedule.

## Interpreting comparisons

For an exact marginal probability, the score of the retained event is the conditional expectation of the more detailed score given that event and the state. With a fixed policy and support, and future states and rewards depending on the action only through what was committed, this preserves the expected policy gradient and removes a conditional variance component. Finite quadrature, rounding and finite-sample training outcomes need independent checks.

`topk_mass` measures how much non-MASK probability the support keeps at the token temperature. The cutoff gap is the raw logit at rank K minus the raw logit at rank K+1 after masking. A positive gap separates the support from outside tokens locally. A zero gap records a tie. Training pools finite nonnegative gaps across all positions, steps, trajectories and ranks before dividing counts. Missing gaps are excluded and empty denominators yield null fractions. These observations only describe sampled paths. They cannot establish separation over the full parameter space.

`derive_seed()` keys each rollout action by group seed, global answer index and denoising step. Resume restores the saved RNG states and completed update count with the same world size. Keep the software, hardware and batch settings stable when checking reproducibility. Different kernels, reduction order or Top-K ties can change sampled trajectories even with identical seeds.
