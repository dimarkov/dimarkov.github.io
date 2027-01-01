---
layout: post
title: "Active Inference as Optimal Control (Part 3): Two-Semiring Message Passing and Tractable MPC"
short_title: "Part 3 · Two-Semiring Message Passing & Tractable MPC"
series: "actinf-mpc"
series_order: 3
series_label: "Series · Part 3 of 3"
date: 2027-01-01
math: true
tags: ["dual control", "belief propagation", "Bethe approximation", "POMDP", "point-based value iteration"]
summary: "What Fel'dbaum's dual control means for active inference, how state, context, and action-transition habit priors unite in one augmented POMDP, why single-chain sum-product belief propagation misses dual control, and how two-semiring Bethe MPC reaches the closed-loop optimum with sub-millisecond decisions."
description: "Dual control, unified state-action-context habit priors, belief-space curvature, and two-semiring point-based MPC solvers for closed-loop active inference."
---

{% assign p2 = site.posts | where: "url", "/blog/active-inference-mpc-part-2-habits/" | first %}
In [*Active Inference, Belief Propagation, and the Bethe Approximation*](https://doi.org/10.1162/neco_a_01108) (Schwöbel, Kiebel & Marković, 2018) and [*Neuronal Message Passing Using Mean-Field, Bethe, and Marginal Approximations*](https://doi.org/10.1038/s41598-018-38246-3) (Parr, Marković, Kiebel & Friston, 2019), we pursued a unified process theory of planning. If planning is Bayesian inference over past and future states, one sum-product belief-propagation algorithm should handle both perception and action selection. Forward sensory messages and backward goal messages would simply meet on the same hidden-state chain.

The hardest test for any such planning algorithm is **dual control**, a concept introduced by [Fel'dbaum (1960)](https://www.mathnet.ru/eng/at12624). Under state or model uncertainty, every action plays two coupled roles at once. First, it steers the physical system toward low-cost goals (**direct control**). Second, it probes the environment so future observations reduce decision-relevant uncertainty and improve later actions (**active estimation**). In fully observed MDPs with known dynamics and costs, or in <span class="term-tip" tabindex="0" data-tip="Certainty equivalence (Simon, 1956; Bar-Shalom &amp; Tse, 1974): a special property of systems such as Linear-Quadratic-Gaussian regulators where future estimation uncertainty does not depend on the chosen actions, allowing state estimation and control to separate with zero probing incentive.">certainty-equivalent</span> linear-quadratic regulators, future uncertainty does not depend on what the agent does. Estimation and control then separate cleanly, and probing carries zero value. By contrast, even when physical states are directly visible, any unknown transition structure, reward parameter, or task context acts as an unobserved latent variable. Learning that unknown MDP structure turns the problem back into a POMDP, just like testing uncertain bandit arms ([Part 1](/blog/active-inference-mpc-part-1-bandits/)) or identifying an active context ({% if p2 %}[Part 2]({{ p2.url }}){% else %}Part 2{% endif %}). Whenever an action changes what the agent will learn, optimal planning requires dual control: weighing immediate movement and effort costs against the downstream cost saved by sharper future beliefs.

Achieving dual control through local message passing has remained an open divide in the factor-graph literature. Minimizing Bethe variational free energy on a single hidden-state chain in `RxInfer.jl` ([Bagaev et al., 2023](https://doi.org/10.21105/joss.05161); [de Vries et al., 2025](https://arxiv.org/abs/2504.14898); [de Vries, 2026](https://arxiv.org/abs/2603.20927)) does not drive the agent toward informative cues. To restore probing, [de Vries et al. (2025)](https://arxiv.org/abs/2504.14898) added extra entropy-dependent factor nodes whose potentials depend circularly on the unknown variational posteriors. Earlier work on branching decision graphs obtained dual control instead through <span class="term-tip" tabindex="0" data-tip="Marginal-MAP and entropy-reweighted message passing (Liu &amp; Ihler, 2012; Lázaro-Gredilla et al., 2024): mixed inference on a branching decision graph that sums over random hidden states and observations while maximizing (or soft-maximizing) over action variables along each observation branch.">marginal-MAP and entropy-reweighted message passing</span> ([Liu & Ihler, 2012](https://arxiv.org/abs/1210.4897); [Lázaro-Gredilla et al., 2024](https://arxiv.org/abs/2406.17863)). Taking the opposite view, [Kaufmann (2026)](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7504418) considers a plain Hidden Markov Model (HMM) chain without extra entropy factors, terminated by a goal factor $$e^{-V(s_T)}$$ for terminal state cost $$V(s_T)$$. He argues that standard sum-product belief propagation on that chain executes the Bellman recursion directly and produces dual control automatically.

Under partial observability, neither single-chain picture holds. Below, we first combine the state, action-transition, and context priors of {% if p2 %}[Part 2]({{ p2.url }}){% else %}Part 2{% endif %} into one general augmented POMDP. On that general model, we show why belief-space curvature prevents single-chain sum-product messages from executing dual control, and how a **two-<span class="term-tip" tabindex="0" data-tip="An algebraic pair of operations used to combine and marginalize local factors on a graph, such as (sum, x) for Bayesian probability marginalization or (soft-min, +) and (min, +) for dynamic-programming cost backups.">semiring</span> hybrid architecture** ([`bethe-mpc`](https://github.com/dimarkov/bethe-mpc)) recovers exact closed-loop dual control with sub-millisecond online decisions.

## Unifying State, Action-Transition, and Context Priors

In {% if p2 %}[Part 2]({{ p2.url }}){% else %}Part 2{% endif %}, habitual behavior entered closed-loop KL control through step-wise action priors ([Schwöbel et al., 2021](https://doi.org/10.1016/j.jmp.2020.102472); [Hranova et al., 2026](https://doi.org/10.1371/journal.pcbi.1015016)). These included stimulus-cued habits $$q_0(a_t \mid s_t, c_t)$$, sticky action-repetition priors $$q_0(a_t \mid a_{t-1}, c_t)$$, and their joint form $$q_0(a_t \mid s_t, a_{t-1}, c_t)$$. To derive message passing and point-based solvers in full generality, we combine all three dependencies into one augmented Markov state

$$
\tilde{s}_t \;=\; (s_t,\, m_t,\, c_t) \;\in\; \tilde{S} \;:=\; S \times (A \cup \{\varnothing\}) \times C.
$$

Here $$s_t \in S$$ is the physical state, and $$m_t = a_{t-1}$$ is the remembered previous action with $$m_0 = \varnothing$$ (or an action-duration pair $$u_{t-1}$$ in the semi-Markov extension from {% if p2 %}[Part 2]({{ p2.url }}){% else %}Part 2{% endif %}). Finally, $$c_t \in C$$ is the behavioral context, which may be observed or latent and switching across time. On $$\tilde{S}$$, transitions, observations, habit priors, and beliefs take one unified POMDP form ([`with_action_memory` in `priors.py`](https://github.com/dimarkov/bethe-mpc/blob/main/src/bethe_mpc/priors.py#L51-L79)):

$$
\begin{aligned}
P(\tilde{s}_{t+1} \mid \tilde{s}_t, a_t) &\;=\; P(s_{t+1}, c_{t+1} \mid s_t, c_t, a_t)\,\delta_{m_{t+1},\, a_t}, \\
P(o_{t+1} \mid \tilde{s}_{t+1}) &\;=\; P(o_{t+1} \mid s_{t+1}, c_{t+1}), \\
q_0(a_t \mid \tilde{s}_t) &\;:=\; q_0(a_t \mid s_t, m_t, c_t), \\
b_t(\tilde{s}_t) &\;=\; \delta_{m_t,\, a_{t-1}}\,b_t(s_t, c_t).
\end{aligned}
$$

Because the agent observes its own actions, the belief $$b_t(\tilde{s}_t)$$ is always a point mass on $$m_t = a_{t-1}$$ times the joint posterior $$b_t(s_t, c_t)$$ over physical state and context. Action memory therefore adds **zero uncertainty** to online filtering.

Let $$Q_\pi$$ denote the trajectory distribution induced by a closed-loop policy $$\pi$$, and let $$P_V$$ denote the passive reference dynamics weighted by habit prior $$q_0$$ and goal factors ([Overview](/blog/active-inference-as-mpc-overview/); {% if p2 %}[Part 2]({{ p2.url }}){% else %}Part 2{% endif %}). Minimizing path-space relative entropy $$D_{\mathrm{KL}}(Q_\pi \parallel P_V)$$ at deliberative precision $$\beta > 0$$ defines our control problem. Because a causal feedback policy $$\pi_t(a_t \mid b_t)$$ can condition only on the current belief $$b_t$$ rather than unobserved components of $$s_t$$ or $$c_t$$, conditioning on history at step $$t$$ yields the general closed-loop KL control objective:

$$
\begin{aligned}
J_\beta(\pi) &\;=\; \mathbb{E}_{Q_\pi}\!\left[\sum_{t=0}^{T-1} c(\tilde{s}_t, a_t) + \sum_{t=1}^{T} C_{T-t+1}(\tilde{s}_t)\right] \\
&\quad\;+\; \frac{1}{\beta}\,\mathbb{E}_{Q_\pi}\!\left[\sum_{t=0}^{T-1} \bar{D}_{\mathrm{KL}}\!\big(\pi_t(\cdot \mid b_t) \,\big\|\, q_0;\, b_t\big)\right], \\
\bar{D}_{\mathrm{KL}}(\pi \parallel q_0;\, b) &\;:=\; \sum_{\tilde{s} \in \tilde{S}} b(\tilde{s})\,D_{\mathrm{KL}}\!\big(\pi(\cdot) \,\big\|\, q_0(\cdot \mid \tilde{s})\big).
\end{aligned}
$$

Here $$c(\tilde{s}, a) = c(s, a, c)$$ is the departure action cost, and $$C_k(\tilde{s}') = C_k(s', c')$$ is the state arrival cost with $$k$$ actions left, which includes terminal goal cost $$V(\tilde{s}_T)$$ at $$k = 1$$. Expanding $$\bar{D}_{\mathrm{KL}}(\pi \parallel q_0;\, b)$$ pulls $$b(\tilde{s})$$ inside the logarithm as a **belief-weighted geometric-mean prior** ([`node_value` and `node_policy` in `priors.py`](https://github.com/dimarkov/bethe-mpc/blob/main/src/bethe_mpc/priors.py#L29-L38)):

$$
\begin{aligned}
\bar{q}_0(a \mid b) &\;:=\; \exp\!\left(\sum_{\tilde{s} \in \tilde{S}} b(\tilde{s}) \ln q_0(a \mid \tilde{s})\right) \\
&\;=\; \prod_{\tilde{s} \in \tilde{S}} q_0(a \mid \tilde{s})^{b(\tilde{s})}.
\end{aligned}
$$

Given current belief $$b$$ and candidate action $$a$$, let $$\hat{b}_a(\tilde{s}') = \sum_{\tilde{s}} P(\tilde{s}' \mid \tilde{s}, a)\,b(\tilde{s})$$ denote the predictive belief before seeing $$o$$, and let $$b_{a, o}(\tilde{s}') = P(o \mid \tilde{s}')\hat{b}_a(\tilde{s}') / P(o \mid b, a)$$ denote the updated posterior after seeing $$o$$. Minimizing over $$\pi_t$$ at each belief node gives the general closed-loop soft-min Bellman recursion for the belief-space cost-to-go $$J_{\beta, k}(b)$$ with $$k$$ actions left (which converges to the deterministic optimal cost-to-go $$J^*_k(b)$$ as $$\beta \to \infty$$):

$$
\begin{aligned}
\bar{c}_k(b, a) &\;=\; \sum_{\tilde{s} \in \tilde{S}} b(\tilde{s})\,c(\tilde{s}, a) \;+\; \sum_{\tilde{s}' \in \tilde{S}} \hat{b}_a(\tilde{s}')\,C_k(\tilde{s}'), \\
Q_{\beta, k}(b, a) &\;=\; \bar{c}_k(b, a) \;+\; \sum_{o \in O} P(o \mid b, a)\,J_{\beta, k-1}(b_{a, o}), \\
J_{\beta, k}(b) &\;=\; -\frac{1}{\beta}\ln \sum_{a \in A} \bar{q}_0(a \mid b)\,\exp\!\big(-\beta\,Q_{\beta, k}(b, a)\big), \\
\pi_{\beta, k}(a \mid b) &\;=\; \bar{q}_0(a \mid b)\,\exp\!\Big(-\beta\,\big[Q_{\beta, k}(b, a) - J_{\beta, k}(b)\big]\Big),
\end{aligned}
$$

with terminal boundary $$J_{\beta, 0}(b) = 0$$. Three structural properties follow directly from this unified recursion:

1. **Action-memory decoupling.** Choosing action $$a$$ overwrites the remembered action deterministically to $$m' = a$$. Consequently, $$Q_{\beta, k}(b, a)$$ depends only on the state-context belief $$b(s, c)$$ and not on $$a_{t-1}$$. The previous action $$a_{t-1}$$ enters only through $$\bar{q}_0(a \mid b)$$ at the soft-min backup.
2. **Exact reduction for observed habit cues.** Suppose $$q_0(a_t \mid s_t, a_{t-1}, c_t)$$ depends only on quantities known at step $$t$$, such as $$a_{t-1}$$, an observed state $$s_t$$ (for instance, grid location), and an identified context $$c_t$$. Then $$\bar{q}_0(a \mid b_t)$$ equals the normalized prior $$q_0(a \mid s_t, a_{t-1}, c_t)$$ directly, recovering the recursion of {% if p2 %}[Part 2]({{ p2.url }}){% else %}Part 2{% endif %}.
3. **Dual control over latent context habits.** When context $$c_t$$ is uncertain and different contexts carry conflicting habits $$q_0(\cdot \mid c_t)$$, Jensen's inequality gives $$\sum_a \bar{q}_0(a \mid b_t) < 1$$. Acting before identifying $$c_t$$ therefore incurs an extra baseline KL cost $$-\frac{1}{\beta}\ln \sum_a \bar{q}_0(a \mid b_t) > 0$$. Because $$\ln \bar{q}_0(a \mid b)$$ is linear in $$b$$, $$J_{\beta, k}(b)$$ remains **concave** in $$b$$ for every $$\beta > 0$$. Dual control thus values probing observations both for resolving goal locations and for disambiguating which context habit applies ([Hranova et al., 2026](https://doi.org/10.1371/journal.pcbi.1015016)).

## The Curvature Obstruction: Why State-Chain Sum-Product Misses Dual Control

Can a single backward sum-product pass on the augmented state chain $$\tilde{s}_t$$ compute this closed-loop dual-control policy without branching over future observations? Suppose we insert actions $$a_t$$ directly into the chain factor graph under the general step-wise factor $$q_0(a_t \mid \tilde{s}_t)\,e^{-\beta\,c(\tilde{s}_t, a_t)}$$ ([Kappen, Gómez & Opper, 2012](https://doi.org/10.1007/s10994-012-5278-7)). One backward `(sum, ×)` sweep on $$\tilde{S}$$ computes state-action weights $$w_k(\tilde{s}, a)$$ and backward goal-likelihood (desirability) messages $$z_k(\tilde{s})$$:

$$
\begin{aligned}
w_k(\tilde{s}, a) &\;=\; e^{-\beta\,c(\tilde{s}, a)} \sum_{\tilde{s}' \in \tilde{S}} P(\tilde{s}' \mid \tilde{s}, a)\,e^{-\beta\,C_k(\tilde{s}')}\,z_{k-1}(\tilde{s}'), \\
z_k(\tilde{s}) &\;=\; \sum_{a \in A} q_0(a \mid \tilde{s})\,w_k(\tilde{s}, a), \qquad z_0(\tilde{s}) = 1.
\end{aligned}
$$

Combining the forward belief $$b_t(\tilde{s})$$ with $$w_k(\tilde{s}, a_t)$$ gives the exact first-action marginal of the posterior over open-loop action sequences in one pass ([`desirability` and `action_marginal` in `messages.py`](https://github.com/dimarkov/bethe-mpc/blob/main/src/bethe_mpc/messages.py#L33-L76) at $$\beta = 1$$ and uniform $$q_0$$):

$$
q(a_t \mid b_t) \;=\; \frac{\sum_{\tilde{s} \in \tilde{S}} b_t(\tilde{s})\,q_0(a_t \mid \tilde{s})\,w_k(\tilde{s}, a_t)}{b_t^\top z_k}.
$$

On a deterministic, fully observed MDP with known dynamics and costs ($$b_t(\tilde{s}) = \delta_{\tilde{s}, \tilde{s}_t}$$), this recursion satisfies $$z_k(\tilde{s}) = \exp(-\beta\,J_{\beta, k}(\delta_{\tilde{s}}))$$ and reproduces soft-min KL control exactly. Under partial observability, dual control disappears completely. Consider the two-step T-maze from the [Overview](/blog/active-inference-as-mpc-overview/), where hidden reward ($$\pm 1.5$$ nats) sits in the Left or Right arm, a cue at the bottom reveals the rewarded arm, and each move costs $$0.1$$ nats. At $$\beta = 1$$ and uniform $$q_0$$, $$q(a_t \mid b_t)$$ matches explicit enumeration of all $$4^2 = 16$$ action sequences to $$3 \times 10^{-17}$$. Yet it assigns `Cue` probability **0.196**, below blind `Left` or `Right` arm gambles at **0.295** each (`Stay` receives **0.214**).

<figure class="blog-fig">
  <img src="/img/blog/actinf-mpc/fig3_1_curvature_and_semirings.svg" alt="Two-panel diagram: Panel A plots the convex sum-product free energy versus the concave closed-loop Bellman cost-to-go across the binary belief simplex; Panel B shows how offline QMDP lower-bound leaves and PBVI alpha-vector upper-bound leaves bracket the exact closed-loop cost-to-go beneath an online depth-d belief tree.">
  <figcaption><strong>Figure 1 · Belief-space curvature reversal and dual-control leaf bounds in Bethe MPC.</strong> <strong>(A)</strong> For a blind gamble on the Left arm (\(\beta = 1\)), the sum-product free energy \(F_{L,L}(b) = -\ln(b^\top z_{L,L})\) is <em>convex</em> in belief \(b\) (dashed red curve with triangle; at \(b = 0.5\), \(F_{L,L}(0.5) = -0.76\) nats lies well below the linear posterior average \(+0.10\) nats on the dotted red line, so resolving uncertainty raises free energy). Taking the minimum expected cost over open-loop sequences (\(\beta \to \infty\)) flips \(J_{\mathrm{OL}}(b)\) <em>concave</em> (dash-dotted blue piecewise-linear curve with square at \(0.00\)). Conditioning the second move on the cue observation drops expected cost to \(-1.30\) nats (solid yellow horizontal line with circle, Fel'dbaum's dual-control probing gain). <strong>(B)</strong> Below an online depth-\(d\) belief tree, dual-free state-level backward messages (QMDP) bound \(J^*_k(b)\) from below while conditional point-based \(\alpha\)-vectors \(\Gamma_k\) bound \(J^*_k(b)\) from above.</figcaption>
</figure>

Two distinct mechanisms destroy dual control on the single state chain (**Figure 1A**):

1. **State-indexed messages erase the probing incentive.** Dual control exists only when future uncertainty depends on current actions. In the chain sweep above, $$z_{k-1}(\tilde{s}')$$ depends on the **underlying state** $$\tilde{s}'$$ rather than the future posterior belief $$b_{a, o}$$. Averaging $$z_{k-1}(\tilde{s}')$$ across $$\hat{b}_a(\tilde{s}')$$ evaluates downstream choices as if $$\tilde{s}'$$ will become fully known at the next step regardless of what the agent does now. This is the sum-product counterpart of the **<span class="term-tip" tabindex="0" data-tip="An offline POMDP approximation (Littman, Cassandra &amp; Kaelbling, 1995) that evaluates the first action under the current belief assuming the hidden state becomes fully observable from the next step onward, removing any multi-step dual-control probing incentive.">QMDP approximation</span>** ([Littman, Cassandra & Kaelbling, 1995](https://doi.org/10.1016/B978-1-55860-377-6.50052-9)). Under `(min, +)` QMDP on the T-maze, `Stay` scores $$-1.40$$ nats against $$-1.30$$ for `Cue`, so the controller waits at the center forever instead of probing the cue.
2. **Convexity versus concavity reverses the value of observations.** By Bayes' rule, posterior beliefs average back to the predictive belief before seeing $$o$$:

   $$
   \sum_{o \in O} P(o \mid b, a)\,b_{a, o}(\tilde{s}') \;=\; \hat{b}_a(\tilde{s}').
   $$

   Whether an informative observation helps or hurts therefore depends entirely on curvature over belief space:
   - Any sum-product free energy $$F_\beta(\hat{b}_a) = -\frac{1}{\beta}\ln(\hat{b}_a^\top z)$$ is **convex** in $$\hat{b}_a$$ because $$-\ln$$ is convex on positive linear functions. By Jensen's inequality,

     $$
     \begin{aligned}
     F_\beta(\hat{b}_a) &\;=\; -\frac{1}{\beta}\ln\!\big(\hat{b}_a^\top z\big) \\
     &\;\le\; \sum_{o \in O} P(o \mid b, a)\,F_\beta(b_{a, o}).
     \end{aligned}
     $$

     In **Figure 1A** ($$\beta = 1$$), committing blindly to `(Left, Left)` gives $$z_{L,L} = [e^{1.4},\, e^{-1.6}]^\top$$ and $$F_{L,L}(0.5) = 0.1 - \ln \cosh(1.5) \approx -0.76$$ nats (`dashed red curve with triangle`), far below the true expected cost $$+0.10$$ nats (`dotted red line`). Future observations **raise** expected sum-product free energy, turning the dual-control value of probing negative.
   - By contrast, the closed-loop soft-min cost-to-go $$J_{\beta, k-1}(b)$$ (and its hard-min limit $$J^*_{k-1}(b)$$) is **concave** in $$b$$ ([Smallwood & Sondik, 1973](https://doi.org/10.1287/opre.21.5.1071)). Jensen's inequality reverses sign:

     $$
     \begin{aligned}
     \sum_{o \in O} P(o \mid b, a)\,J_{\beta, k-1}(b_{a, o}) &\;\le\; J_{\beta, k-1}(\hat{b}_a), \\
     \mathrm{EVSI}_\beta(b, a) &\;:=\; J_{\beta, k-1}(\hat{b}_a) \\
     &\quad\;-\; \sum_{o \in O} P(o \mid b, a)\,J_{\beta, k-1}(b_{a, o}) \;\ge\; 0.
     \end{aligned}
     $$

     In **Figure 1A** ($$\beta \to \infty$$), open-loop planning scores $$J_{\mathrm{OL}}(0.5) = 0.00$$ (`dash-dotted blue curve with square`), whereas closed-loop cue probing drops to $$-1.30$$ nats (`solid yellow line with circle`). That vertical drop is **DeGroot expected value of sample information (EVSI)** ([Overview](/blog/active-inference-as-mpc-overview/); [Part 1](/blog/active-inference-mpc-part-1-bandits/)), which quantifies Fel'dbaum's dual effect.

Writing the closed-loop desirability $$\psi_k(b) := \exp(-\beta\,J_{\beta, k}(b))$$ directly in belief space makes the discrepancy explicit:

$$
\begin{aligned}
\psi_k(b) &\;=\; \sum_{a \in A} \bar{q}_0(a \mid b)\,e^{-\beta\,\bar{c}_k(b, a)} \\
&\qquad\;\times\; \prod_{o \in O} \Big[\psi_{k-1}(b_{a, o})\Big]^{P(o \mid b, a)}.
\end{aligned}
$$

Compared with the linear state-chain sweep $$b_t^\top z_k$$, exact closed-loop desirability contains **two nonlinear geometric means** over beliefs: $$\bar{q}_0(a \mid b) = \prod_{\tilde{s}} q_0(a \mid \tilde{s})^{b(\tilde{s})}$$ across uncertain state-context habits, and $$\prod_o [\psi_{k-1}(b_{a, o})]^{P(o \mid b, a)}$$ across future posterior beliefs ([Kaufmann, 2026](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7504418)). This resolves all three threads from the introduction:

- **Scope of state-chain sum-product ([Kaufmann, 2026](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7504418)).** State-chain `(sum, ×)` belief propagation executes optimal control only when there is **no dual effect**. This includes deterministic or <span class="term-tip" tabindex="0" data-tip="Linearly solvable MDPs (Todorov, 2009; Kappen, Gómez &amp; Opper, 2012): known-model, fully observed control problems where deterministic transitions or KL-penalized transition control allow the exponential transform z(s) = exp(-β J(s)) to turn the Bellman recursion into a linear sum-product sweep.">linearly solvable</span> fully observed MDPs with known models, as well as certainty-equivalent regulators. Whenever observations inform downstream actions about hidden states or unknown model structure, the geometric mean over $$b_{a, o}$$ cannot fold onto a single state-chain HMM.
- **Why [`RxInfer.jl`](https://doi.org/10.21105/joss.05161) needed extra entropy factors.** Restricting planning to a single hidden-state chain removed the observation branching that makes $$J_{\beta, k}(b)$$ concave. The posterior-entropy factor nodes of [de Vries et al. (2025)](https://arxiv.org/abs/2504.14898) act as a manual dual-control patch for those omitted observation branches.
- **State chains versus branching decision graphs.** This obstruction rules out `(sum, ×)` planning on a *non-branching state chain*, not factor graphs as a whole. Factor graphs recover dual control when unrolled over branching action-observation histories and solved with `(max, sum)` or `(soft-max, sum)` entropy-reweighted messages ([Liu & Ihler, 2012](https://arxiv.org/abs/1210.4897); [Lázaro-Gredilla et al., 2024](https://arxiv.org/abs/2406.17863)). Graphically, that unrolled schedule is equivalent to the online belief tree below.

## Two-Semiring Message Passing: Separating Filtering from Dual-Control Backups

Separating perception from multi-step control replaces single-chain sum-product planning with a **two-semiring architecture** ([`bethe-mpc`](https://github.com/dimarkov/bethe-mpc)). Forward perception runs in the probability semiring `(sum, ×)`. Backward planning runs in the dynamic-programming semiring `(soft-min, +)` for general $$\beta > 0$$ and general habit prior $$q_0(a \mid \tilde{s}) = q_0(a \mid s, a_-, c)$$, reducing smoothly to `(min, +)` over prior-admissible actions as $$\beta \to \infty$$:

1. **Forward message: `(sum, ×)` Bayesian state-and-context filter ([`posterior` in `pomdp.py`](https://github.com/dimarkov/bethe-mpc/blob/main/src/bethe_mpc/pomdp.py#L18-L21)).**
   At each step, realized action $$a_t$$ and observation $$o_{t+1}$$ update the joint state-context belief $$b_t(s, c)$$ while updating action memory deterministically to $$m_{t+1} = a_t$$:

   $$
   \begin{aligned}
   \hat{b}_{t+1}(s', c') &\;=\; \sum_{s \in S,\, c \in C} P(s', c' \mid s, c, a_t)\,b_t(s, c), \\
   b_{t+1}(s', c') &\;=\; \frac{P(o_{t+1} \mid s', c')\,\hat{b}_{t+1}(s', c')}{\sum_{s'', c''} P(o_{t+1} \mid s'', c'')\,\hat{b}_{t+1}(s'', c'')}, \\
   b_{t+1}(\tilde{s}') &\;=\; \delta_{m',\, a_t}\,b_{t+1}(s', c').
   \end{aligned}
   $$

   Future goal potentials never propagate backward into $$b_t$$. Perceptual and contextual beliefs therefore remain unbiased by reward preferences, providing accurate uncertainty estimates for dual-control planning.

2. **Backward messages: `(soft-min, +)` value bounds that bracket dual control offline.**
   We bracket the exact closed-loop cost-to-go $$J_{\beta, k}(b)$$ between two compact state-indexed representations on $$\tilde{S}$$ (**Figure 1B**):
   - **Dual-free lower bound (soft-min QMDP state pass, [`backward_values` in `messages.py`](https://github.com/dimarkov/bethe-mpc/blob/main/src/bethe_mpc/messages.py#L20-L30) and [`qmdp_leaf` in `planners.py`](https://github.com/dimarkov/bethe-mpc/blob/main/src/bethe_mpc/planners.py#L25-L28)):**

     $$
     \begin{aligned}
     Q^{\mathrm{MDP}}_{\beta, k}(\tilde{s}, a) &\;=\; c(\tilde{s}, a) \\
     &\quad\;+\; \sum_{\tilde{s}' \in \tilde{S}} P(\tilde{s}' \mid \tilde{s}, a)\,\Big[C_k(\tilde{s}') + V^{\mathrm{MDP}}_{\beta, k-1}(\tilde{s}')\Big], \\
     V^{\mathrm{MDP}}_{\beta, k}(\tilde{s}) &\;=\; -\frac{1}{\beta}\ln \sum_{a \in A} q_0(a \mid \tilde{s})\,\exp\!\Big(-\beta\,Q^{\mathrm{MDP}}_{\beta, k}(\tilde{s}, a)\Big), \\
     J^{\mathrm{QMDP}}_{\beta, k}(b) &\;=\; -\frac{1}{\beta}\ln \sum_{a \in A} \bar{q}_0(a \mid b)\,\exp\!\Big(-\beta\,b^\top Q^{\mathrm{MDP}}_{\beta, k}(\cdot, a)\Big),
     \end{aligned}
     $$

     with $$V^{\mathrm{MDP}}_{\beta, 0}(\tilde{s}) = 0$$. Because $$P(\tilde{s}' \mid \tilde{s}, a)$$ sets $$m' = a$$, $$Q^{\mathrm{MDP}}_{\beta, k}$$ depends only on $$(s, c, a)$$ and requires one fast matrix sweep independent of $$\lvert O \rvert$$. It assumes all state and context uncertainty resolves for free after one step, pricing pure pragmatic control without multi-step dual control.
   - **Conditional-plan upper bound (<span class="term-tip" tabindex="0" data-tip="An offline POMDP solver (Pineau, Gordon &amp; Thrun, 2003) that approximates the concave cost-to-go at a finite set of reachable belief points using linear state-cost hyperplanes (alpha-vectors), each encoding a complete closed-loop conditional policy tree.">Point-Based Value Iteration</span> $$\alpha$$-vectors, [`_backup` in `pbvi.py`](https://github.com/dimarkov/bethe-mpc/blob/main/src/bethe_mpc/pbvi.py#L31-L53); [Pineau et al., 2003](https://ijcai.org/proceedings/2003/146); [Kurniawati et al., 2008](https://doi.org/10.15607/RSS.2008.IV.009)):**
     We sample reachable beliefs $$B_k$$ from simulated rollouts and back up a set $$\Gamma_k$$ of linear state-cost vectors $$\alpha \in \mathbb{R}^{\lvert \tilde{S} \rvert}$$. At each belief $$b \in B_k$$, we pick the best continuation vector $$\alpha'_{b, a, o} \in \Gamma_{k-1}$$ after every observation $$o$$, form candidate action vectors $$\alpha_{b, a}$$, and mix them under the soft-min policy $$\pi_b$$ together with the step-wise KL control price:

     $$
     \begin{aligned}
     \alpha'_{b, a, o} &\;=\; \arg\min_{\alpha' \in \Gamma_{k-1}} \sum_{\tilde{s}' \in \tilde{S}} \hat{b}_a(\tilde{s}')\,P(o \mid \tilde{s}')\,\alpha'(\tilde{s}'), \\
     \alpha_{b, a}(\tilde{s}) &\;=\; c(\tilde{s}, a) \;+\; \sum_{\tilde{s}' \in \tilde{S}} P(\tilde{s}' \mid \tilde{s}, a)\,C_k(\tilde{s}') \\
     &\quad\;+\; \sum_{\tilde{s}' \in \tilde{S},\, o \in O} P(\tilde{s}' \mid \tilde{s}, a)\,P(o \mid \tilde{s}')\,\alpha'_{b, a, o}(\tilde{s}'), \\
     \pi_b(a) &\;\propto\; \bar{q}_0(a \mid b)\,\exp\!\big(-\beta\,b^\top \alpha_{b, a}\big), \\
     \alpha^{\beta}_b(\tilde{s}) &\;=\; \sum_{a \in A} \pi_b(a)\,\Big[\alpha_{b, a}(\tilde{s}) + \frac{1}{\beta} \ln \frac{\pi_b(a)}{q_0(a \mid \tilde{s})}\Big].
     \end{aligned}
     $$

     Again, $$\alpha_{b, a}(\tilde{s})$$ depends only on $$(s, c)$$, while the remembered action $$a_-$$ enters linearly in the final step through $$-\frac{1}{\beta}\ln q_0(a \mid s, a_-, c)$$. As $$\beta \to \infty$$, $$\pi_b$$ concentrates on the best root action and $$\alpha^{\beta}_b$$ reduces to $$\arg\min_{\{\alpha_{b, a}\}} (b^\top \alpha_{b, a})$$. Because every $$\alpha^{\beta}_b \in \Gamma_k$$ evaluates a valid closed-loop randomized conditional plan (probe, observe, switch action against $$q_0$$, and act), its expectation upper-bounds $$J_{\beta, k}(b)$$ across all beliefs $$b$$ for every $$\beta > 0$$:

     $$
     \begin{aligned}
     J^{\mathrm{QMDP}}_{\beta, k}(b) &\;\le\; J_{\beta, k}(b), \\
     J_{\beta, k}(b) &\;\le\; \min_{\alpha \in \Gamma_k}\,(b^\top \alpha) \;=\; J^{\mathrm{PBVI}}_{\beta, k}(b).
     \end{aligned}
     $$

     In the deterministic $$\beta \to \infty$$ limit, this pair reduces to the hard-min bracket $$J^{\mathrm{QMDP}}_k(b) \le J^*_k(b) \le J^{\mathrm{PBVI}}_k(b)$$ illustrated in **Figure 1B**. The bracket gap $$J^{\mathrm{PBVI}}_{\beta, k}(b) - J^{\mathrm{QMDP}}_{\beta, k}(b)$$ bounds the remaining cost of hidden uncertainty that active dual-control probing can eliminate. Crucially, this piecewise-linear $$\alpha$$-vector structure holds for general $$q_0(a \mid s, a_-, c)$$ because both task costs and expected path-space KL divergences are linear in $$b$$. By contrast, nonlinear state-entropy bonuses in standard Expected Free Energy ([Overview](/blog/active-inference-as-mpc-overview/)) break $$\alpha$$-vector linearity.

3. **Joining forward and backward messages online: Depth-$$d$$ receding-horizon belief tree ([`tree_values` in `planners.py`](https://github.com/dimarkov/bethe-mpc/blob/main/src/bethe_mpc/planners.py#L31-L55), [`rollouts` in `simulate.py`](https://github.com/dimarkov/bethe-mpc/blob/main/src/bethe_mpc/simulate.py#L60-L100)).**
   At each real decision step with $$k$$ actions left, the controller expands an observation-branching belief tree of depth $$d \le k$$ (for $$1 \le m \le d$$):

   $$
   \begin{aligned}
   Q^m_{\beta, j}(b, a) &\;=\; \bar{c}_j(b, a) \;+\; \sum_{o \in O} P(o \mid b, a)\,J^{m-1}_{\beta, j-1}(b_{a, o}), \\
   J^m_{\beta, j}(b) &\;=\; -\frac{1}{\beta}\ln \sum_{a \in A} \bar{q}_0(a \mid b)\,\exp\!\Big(-\beta\,Q^m_{\beta, j}(b, a)\Big),
   \end{aligned}
   $$

   grounded at the leaves $$m = 0$$ by $$J^0_{\beta, k-d}(b) \in \{J^{\mathrm{QMDP}}_{\beta, k-d}(b),\, J^{\mathrm{PBVI}}_{\beta, k-d}(b)\}$$. Online branching captures exact short-horizon dual control over the next $$d$$ observations, while PBVI leaves supply pre-compiled multi-step probing plans beyond depth $$d$$.

### What Changes Under Parameter Uncertainty?

In both [Schwöbel et al. (2021)](https://doi.org/10.1016/j.jmp.2020.102472) and [Hranova et al. (2026)](https://doi.org/10.1371/journal.pcbi.1015016), the agent does not start with known transition, outcome, or habit matrices. Instead, it learns environment parameters $$\boldsymbol{\theta}_{\text{env}}$$ and habit parameters $$\boldsymbol{\theta}_{\text{hab}}$$ across trials under conjugate Dirichlet priors. Introducing continuous parameter uncertainty $$\boldsymbol{\theta} = (\boldsymbol{\theta}_{\text{env}}, \boldsymbol{\theta}_{\text{hab}}) \in \Theta$$ leaves the variational geometry intact while modifying three computational steps of the two-semiring solver:

- **What stays invariant (curvature and variational habit weights).** Treating static or slowly drifting parameters $$\boldsymbol{\theta}$$ as unobserved latent variables defines a <span class="term-tip" tabindex="0" data-tip="Bayes-Adaptive POMDP (Ross, Pineau, Chaib-draa &amp; Kreitmann, 2011): a POMDP whose hidden state augments the discrete system state with unknown continuous transition, observation, or habit parameters θ so model learning and control are solved jointly as belief-space planning.">Bayes-Adaptive POMDP</span> ([Ross et al., 2011](https://www.jmlr.org/papers/volume12/ross11a/ross11a.pdf)) over $$(\tilde{s}_t, \boldsymbol{\theta})$$. Any fixed conditional policy tree still has a well-defined expected cost $$\alpha(\tilde{s}, \boldsymbol{\theta})$$, so expected cost remains linear in the joint belief $$b_t(\tilde{s}, \boldsymbol{\theta})$$. Consequently, $$J_{\beta, k}(b)$$ stays **concave** in $$b_t(\tilde{s}, \boldsymbol{\theta})$$, whereas single-chain sum-product free energy stays **convex**. Closed-loop dual control therefore probes unknown transition and reward parameters through the same DeGroot EVSI mechanism as discrete hidden states ([Part 1](/blog/active-inference-mpc-part-1-bandits/)). Likewise, when a habit row $$q_0(\cdot \mid \tilde{s}, \boldsymbol{\theta}_{\text{hab}})$$ follows a Dirichlet belief $$\mathrm{Dir}(\boldsymbol{\eta}_{\tilde{s}})$$ with pseudo-counts $$\boldsymbol{\eta}_{\tilde{s}}$$, averaging $$\ln q_0$$ inside $$\bar{D}_{\mathrm{KL}}$$ replaces $$\ln q_0(a \mid \tilde{s})$$ in $$\bar{q}_0(a \mid b)$$ with the digamma expectation of [Schwöbel et al. (2021)](https://doi.org/10.1016/j.jmp.2020.102472) and [Hranova et al. (2026)](https://doi.org/10.1371/journal.pcbi.1015016):

  $$
  \mathbb{E}_{\mathrm{Dir}(\boldsymbol{\eta}_{\tilde{s}})}\!\big[\ln \theta_{\text{hab},\, \tilde{s}, a}\big] \;=\; \psi_0(\eta_{\tilde{s}, a}) \;-\; \psi_0\!\left(\sum_{a' \in A} \eta_{\tilde{s}, a'}\right),
  $$

  where $$\psi_0(u) = \frac{d}{du}\ln\Gamma(u)$$ is the digamma function.
- **Factored forward filtering under latent states and contexts.** When $$s_t$$ or $$c_t$$ is partially observed, exact `(sum, ×)` updates over $$(\tilde{s}_t, \boldsymbol{\theta})$$ turn a Dirichlet prior into a mixture of Dirichlets. Because that mixture grows exponentially over time ([Ross et al., 2011](https://www.jmlr.org/papers/volume12/ross11a/ross11a.pdf)), online filtering projects the posterior back onto a factored variational family $$b_t(s_t, c_t)\,\mathrm{Dir}(\boldsymbol{\theta};\, \boldsymbol{\eta}_t)$$ using soft state-context responsibilities ([Schwöbel et al., 2021](https://doi.org/10.1016/j.jmp.2020.102472); [Hranova et al., 2026](https://doi.org/10.1371/journal.pcbi.1015016)). Importantly, factorizing $$(s_t, c_t)$$ and $$\boldsymbol{\theta}$$ in the *forward filter* does not remove parameter exploration. Under-exploration in those models arose only because future lookahead did not branch $$(b_{a, o}, \boldsymbol{\eta}_{a, o})$$ across hypothetical observations $$o$$.
- **From finite $$\alpha$$-vectors to parameter-sampled or EVSI leaves.** Over continuous $$\Theta$$, $$\alpha(\tilde{s}, \boldsymbol{\theta})$$ becomes a polynomial in $$\boldsymbol{\theta}_{\text{env}}$$ ([Poupart et al., 2006](https://doi.org/10.1145/1143844.1143932)) rather than a finite vector in $$\mathbb{R}^{\lvert \tilde{S} \rvert}$$. Tracking Dirichlet counts $$\boldsymbol{\eta}_t$$ explicitly expands the count lattice as $$\mathcal{O}(t^{\dim \Theta})$$. Two approximations keep the backward pass tractable and connect [Part 1](/blog/active-inference-mpc-part-1-bandits/) directly to PBVI. First, online depth-$$d$$ branching can update pseudo-counts $$\boldsymbol{\eta}_t \to \boldsymbol{\eta}_{a, o}$$ along each observation branch and evaluate parameter continuation value at the leaves using the $$m$$-sample DeGroot EVSI approximation from [Part 1](/blog/active-inference-mpc-part-1-bandits/). Second, inter-trial replay can draw $$M$$ parameter samples $$\{\boldsymbol{\theta}^{(m)}\}_{m=1}^M \sim \mathrm{Dir}(\boldsymbol{\eta}_t)$$ ([Ross et al., 2011](https://www.jmlr.org/papers/volume12/ross11a/ross11a.pdf)), reducing $$(\tilde{s}, \boldsymbol{\theta}^{(m)})$$ to a finite space of size $$M\lvert \tilde{S} \rvert$$ on which the linear PBVI backup above runs unchanged.

## Scaling Benchmark: Multi-Step Dual Control Over Distant Noisy Cues

To isolate multi-step dual control without finite-temperature sampling noise, we evaluated [`bethe-mpc`](https://github.com/dimarkov/bethe-mpc) ([`run_solvers.py`](https://github.com/dimarkov/bethe-mpc/blob/main/experiments/run_solvers.py)) in the deterministic $$\beta \to \infty$$ (`(min, +)`) limit across T-mazes with increasing cue distance. The cue sits at the end of an uninformative corridor of length $$d_{\text{cue}} \in \{1, 2, 3, 4, 5\}$$ cells. Each cue reading is **75% accurate**, and staying for an extra reading costs $$0.05$$ nats. Entering an arm yields terminal reward $$\pm r$$ with $$r = 2.0$$ nats, each location move costs $$0.10$$ nats, and the horizon is $$H = d_{\text{cue}} + 4 \in \{5, 6, 7, 8, 9\}$$ actions.

This task stresses dual control in two ways at once. First, probing requires **delayed investment**: the agent must pay $$d_{\text{cue}}$$ movement steps down a silent corridor before receiving a single bit of information. Second, probing at the end of the corridor is **sequential and adaptive**. After one noisy 75% cue reading, the controller must decide online whether to pay $$0.05$$ nats for another reading or commit immediately to an arm.

<figure class="blog-fig">
  <img src="/img/blog/actinf-mpc/fig3_2_solver_scaling.svg" alt="Two-panel benchmark across cue corridor distances 1 to 5 (horizons 5 to 9): Panel A plots mean episode cost over 2,000 episodes for exact full tree, PBVI depth-1 leaves, tree depths 2 and 4 over QMDP leaves, and QMDP; Panel B plots compiled online decision latency in milliseconds on a log scale from 0.003 ms to 2,570 ms.">
  <figcaption><strong>Figure 2 · Multi-step dual-control optimality and compiled decision latency on distant, noisy cues.</strong> Evaluation in the deterministic \(\beta \to \infty\) limit across 2,000 simulated episodes per corridor distance \(d_{\text{cue}} \in \{1..5\}\) (horizon \(H = d_{\text{cue}} + 4\), cue accuracy 0.75, extra sample cost 0.05 nats, shaded \(\pm 1\) SE). <strong>(A)</strong> Dual-free <code>QMDP (depth 0)</code> (dash-dotted red line with diamonds) remains at the start forever (cost 0.00). Fixed-depth trees over QMDP leaves at depth 2 (dotted purple line with triangles) and depth 4 (dashed blue line with squares) walk to the cue only when \(d \ge d_{\text{cue}}\) and buy multiple noisy readings only when \(d \ge d_{\text{cue}} + 2\). Depth-1 lookahead over <code>PBVI leaves (d=1)</code> (solid yellow line with circles) tracks the analytical <code>Exact full tree</code> dual-control optimum (dashed green line) within Monte Carlo error at every distance, averaging 2.38 cue readings even after a 5-step corridor. <strong>(B)</strong> Post-compile median JAX decision latency on a log scale: compiled full belief-tree search (dashed green line) scales exponentially as \(8^{H-1}\) from 0.61 ms at \(H = 5\) to <strong>2,568 ms</strong> at \(H = 9\), whereas compiled online decisions with PBVI leaves take <strong>0.036–0.070 ms</strong> (solid yellow line with circles, over \(36,000\times\) faster online after 5.8–14.0 s of offline belief backups).</figcaption>
</figure>

**Figure 2** and the table below summarize how the solvers trade online branching depth against offline leaf quality. The top two rows give exact analytical values at the initial prior $$b_0$$, while the bottom four rows report 2,000-episode Monte Carlo mean costs ($$\pm 1$$ standard error). All latencies measure post-compile median execution time per root decision:

<div class="table-wrap">
<table>
  <thead>
    <tr>
      <th>Solver</th>
      <th>Dist 1 (\(H=5\))</th>
      <th>Dist 2 (\(H=6\))</th>
      <th>Dist 3 (\(H=7\))</th>
      <th>Dist 4 (\(H=8\))</th>
      <th>Dist 5 (\(H=9\))</th>
      <th>Compiled Latency</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><strong>Exact Full Belief Tree (analytical)</strong></td>
      <td>\(-1.11\)</td>
      <td>\(-1.01\)</td>
      <td>\(-0.91\)</td>
      <td>\(-0.81\)</td>
      <td>\(-0.71\)</td>
      <td>0.61 ms → <strong>2,568 ms</strong></td>
    </tr>
    <tr>
      <td><strong>PBVI \(\alpha\)-Vector Bound (analytical)</strong></td>
      <td><strong>\(-1.11\)</strong></td>
      <td><strong>\(-1.01\)</strong></td>
      <td><strong>\(-0.91\)</strong></td>
      <td><strong>\(-0.81\)</strong></td>
      <td><strong>\(-0.71\)</strong></td>
      <td>(5.8–14.0 s offline)</td>
    </tr>
    <tr>
      <td><strong>QMDP (depth 0, rollout)</strong></td>
      <td>\(0.00\)</td>
      <td>\(0.00\)</td>
      <td>\(0.00\)</td>
      <td>\(0.00\)</td>
      <td>\(0.00\)</td>
      <td>0.003 ms</td>
    </tr>
    <tr>
      <td><strong>Tree depth 2 + QMDP (rollout)</strong></td>
      <td>\(-0.84 \pm 0.04\)</td>
      <td>\(-0.65 \pm 0.04\)</td>
      <td>\(0.00\)</td>
      <td>\(0.00\)</td>
      <td>\(0.00\)</td>
      <td>0.020–0.030 ms</td>
    </tr>
    <tr>
      <td><strong>Tree depth 4 + QMDP (rollout)</strong></td>
      <td>\(-1.12 \pm 0.03\)</td>
      <td>\(-0.97 \pm 0.03\)</td>
      <td>\(-0.66 \pm 0.04\)</td>
      <td>\(-0.46 \pm 0.04\)</td>
      <td>\(0.00\)</td>
      <td>0.30–1.06 ms</td>
    </tr>
    <tr>
      <td><strong>Depth 1 + PBVI leaves (rollout)</strong></td>
      <td><strong>\(-1.12 \pm 0.03\)</strong></td>
      <td><strong>\(-1.01 \pm 0.03\)</strong></td>
      <td><strong>\(-0.87 \pm 0.03\)</strong></td>
      <td><strong>\(-0.77 \pm 0.03\)</strong></td>
      <td><strong>\(-0.73 \pm 0.03\)</strong></td>
      <td><strong>0.036–0.070 ms</strong></td>
    </tr>
  </tbody>
</table>
</div>

Three dual-control lessons stand out:

- **Horizon myopia of dual-free QMDP leaves.** A depth-$$d$$ tree over QMDP leaves (`dotted purple line with triangles` for $$d = 2$$, `dashed blue line with squares` for $$d = 4$$) values walking toward the cue only when $$d \ge d_{\text{cue}}$$. When $$d < d_{\text{cue}}$$, the dual-free QMDP leaf assumes context uncertainty will disappear even if the agent waits at the start, making `Stay` look cheaper than walking down the corridor. Even after reaching the cue, sequential confirmatory probing requires $$d \ge d_{\text{cue}} + 2$$.
- **Multi-step dual control compressed into linear leaves.** Each PBVI $$\alpha$$-vector pre-compiles a full contingent probing strategy. The agent walks $$d_{\text{cue}}$$ steps down the corridor and takes a second confirmatory reading of the 75% cue. It buys a third tie-breaker reading only when the first two disagree ($$2.375$$ expected readings), and then enters the leading arm. After four offline rounds of 512 simulated episodes (`5.8–14.0 s` total), PBVI's analytical upper bound matches the exact dual-control optimum ($$-1.10625$$ to $$-0.70625$$ nats) to $$10^{-15}$$ at every distance. Online, **a single step of lookahead ($$d = 1$$, `solid yellow line with circles`) decides in under 70 microseconds**, over $$36,000\times$$ faster than compiled full-tree search at $$H = 9$$.
- **Why depth-1 PBVI is exact here, and how scaling changes in larger POMDPs.** In this corridor benchmark (`8` to `16` physical states), the agent observes its grid cell deterministically. Reachable beliefs vary along a one-dimensional context probability (`P(Left)` at each cell), which four rounds of 512 episodes (`2,048` unpruned $$\alpha$$-vectors per stage) cover densely. Adding action memory $$a_{t-1}$$ or multiple latent factors expands $$\tilde{S}$$, where keeping thousands of unpruned $$\alpha$$-vectors neither saturates at $$d = 1$$ nor stays below $$70\;\mu\text{s}$$. Scaling the same architecture to high-dimensional belief spaces requires pruning redundant vectors that are never optimal at reachable beliefs, as in <span class="term-tip" tabindex="0" data-tip="SARSOP (Kurniawati, Hsu &amp; Lee, 2008): Successive Approximations of Reachable Spaces under Optimal Policies, a point-based POMDP algorithm that prunes dominated alpha-vectors and focuses backups on beliefs reachable under near-optimal control.">SARSOP</span> ([Kurniawati et al., 2008](https://doi.org/10.15607/RSS.2008.IV.009)). Those pruned leaves can then be paired with deeper online branching ($$d \ge 2$$) or factored value approximations.

## Functional Division of Labor: Filtering, Offline Replay, and Shallow Dual Control

Separating forward `(sum, ×)` filtering from backward `(soft-min, +)` dual-control backups also suggests a clean functional architecture for cognitive modeling. It avoids both our 2018 open-loop sequence enumerator and deep online tree search (*Sophisticated Inference*, [Friston et al., 2021](https://doi.org/10.1162/neco_a_01351)):

- **Bayesian sensory and context filtering** runs fast, local `(sum, ×)` updates on $$b_t(s_t, c_t)$$ strictly from past actions and observations, keeping state and context uncertainty estimates free of goal-driven optimism bias.
- **Offline trajectory replay** during rest or inter-trial intervals simulates episodes under current Dirichlet parameter beliefs $$\mathrm{Dir}(\boldsymbol{\eta}_t)$$ on $$\tilde{s}_t = (s_t, a_{t-1}, c_t)$$ to consolidate a compact bank of conditional $$\alpha$$-vectors $$\Gamma_k$$ alongside general habitual priors $$q_0(a_t \mid s_t, a_{t-1}, c_t)$$ ({% if p2 %}[Part 2]({{ p2.url }}){% else %}Part 2{% endif %}).
- **Shallow online executive branching** expands only a depth-1 or depth-2 belief tree at decision time. It invests deliberative precision $$\beta$$ to override $$q_0$$ whenever the dual-control EVSI gap between lower and upper bounds justifies the KL control cost.

This functional split makes a testable behavioral prediction. Disrupting inter-trial offline replay or restricting online planning budgets should selectively impair distant contingent probing ($$d_{\text{cue}} \ge 3$$) while sparing immediate cue use ($$d_{\text{cue}} = 1$$) and habitual execution.

Across this series ([Overview](/blog/active-inference-as-mpc-overview/), [Part 1](/blog/active-inference-mpc-part-1-bandits/), {% if p2 %}[Part 2]({{ p2.url }}){% else %}Part 2{% endif %}, and Part 3), viewing active inference as closed-loop stochastic optimal control preserves the core strength of the variational framework. Perception, goal-directed dual control, and general state-action-context habits all share one probabilistic cost scale. At the same time, replacing open-loop sequence scoring and separate entropy bonuses with belief-space dynamic programming connects generative-model agents directly to tractable Model Predictive Control.

## References

- Bagaev, D. V., Podusenko, A., & de Vries, B. (2023). [RxInfer: A Julia package for reactive real-time Bayesian inference](https://doi.org/10.21105/joss.05161). *JOSS*, 8(84), 5161.
- de Vries, B., Nuijten, W., van de Laar, T., et al. (2025). [Expected free energy-based planning as variational inference](https://arxiv.org/abs/2504.14898). *arXiv:2504.14898*.
- de Vries, B. (2026). [Active inference for physical AI agents: An engineering perspective](https://arxiv.org/abs/2603.20927). *arXiv:2603.20927*.
- Fel'dbaum, A. A. (1960). [Dual control theory. I](https://www.mathnet.ru/eng/at12624). *Automation and Remote Control*, 21(9), 874–880.
- Friston, K., Da Costa, L., Hafner, D., Hesp, C., & Parr, T. (2021). [Sophisticated inference](https://doi.org/10.1162/neco_a_01351). *Neural Computation*, 33(3), 713–763.
- Hranova, S., Kiebel, S. J., Smolka, M. N., & Schwöbel, S. (2026). [Nonparametric Bayesian contextual control: Integrating automatisation and prior knowledge for stable adaptive behaviour](https://doi.org/10.1371/journal.pcbi.1015016). *PLOS Computational Biology*, 22(12), e1015016.
- Kappen, H. J., Gómez, V., & Opper, M. (2012). [Optimal control as a graphical model inference problem](https://doi.org/10.1007/s10994-012-5278-7). *Machine Learning*, 87(2), 159–182.
- Kaufmann, R. (2026). [*Active Inference is Optimal Control*](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7504418). SSRN 7504418.
- Kurniawati, H., Hsu, D., & Lee, W. S. (2008). [SARSOP: Efficient point-based POMDP planning by approximating optimally reachable belief spaces](https://doi.org/10.15607/RSS.2008.IV.009). *Robotics: Science and Systems IV*.
- Lázaro-Gredilla, M., Ku, L. Y., Murphy, K. P., & George, D. (2024). [What type of inference is planning?](https://arxiv.org/abs/2406.17863) *arXiv:2406.17863*.
- Littman, M. L., Cassandra, A. R., & Kaelbling, L. P. (1995). [Learning policies for partially observable environments: Scaling up](https://doi.org/10.1016/B978-1-55860-377-6.50052-9). *Machine Learning Proceedings 1995 (ICML)*, 362–370.
- Liu, Q., & Ihler, A. (2012). [Belief propagation for structured decision making](https://arxiv.org/abs/1210.4897). *UAI* ([arXiv:1210.4897](https://arxiv.org/abs/1210.4897)).
- Parr, T., Marković, D., Kiebel, S. J., & Friston, K. J. (2019). [Neuronal message passing using mean-field, Bethe, and marginal approximations](https://doi.org/10.1038/s41598-018-38246-3). *Scientific Reports*, 9, 1889.
- Pineau, J., Gordon, G., & Thrun, S. (2003). [Point-based value iteration: An anytime algorithm for POMDPs](https://ijcai.org/proceedings/2003/146). *IJCAI*, 1025–1032.
- Poupart, P., Vlassis, N., Hoey, J., & Regan, K. (2006). [An analytic solution to discrete Bayesian reinforcement learning](https://doi.org/10.1145/1143844.1143932). *Proceedings of the 23rd International Conference on Machine Learning (ICML)*, 697–704.
- Ross, S., Pineau, J., Chaib-draa, B., & Kreitmann, P. (2011). [A Bayesian approach for learning and planning in partially observable Markov decision processes](https://www.jmlr.org/papers/volume12/ross11a/ross11a.pdf). *Journal of Machine Learning Research*, 12, 1729–1770.
- Schwöbel, S., Kiebel, S. J., & Marković, D. (2018). [Active inference, belief propagation, and the Bethe approximation](https://doi.org/10.1162/neco_a_01108). *Neural Computation*, 30(9), 2530–2567.
- Schwöbel, S., Marković, D., Smolka, M. N., & Kiebel, S. J. (2021). [Balancing control: A Bayesian interpretation of habitual and goal-directed behavior](https://doi.org/10.1016/j.jmp.2020.102472). *Journal of Mathematical Psychology*, 100, 102472.
- Smallwood, R. D., & Sondik, E. J. (1973). [The optimal control of partially observable Markov processes over a finite horizon](https://doi.org/10.1287/opre.21.5.1071). *Operations Research*, 21(5), 1071–1088.
