---
layout: post
title: "Active Inference as Optimal Control (Part 2): Habits as Action-Transition Priors"
short_title: "Part 2 · Habits as Action-Transition Priors"
series: "actinf-mpc"
series_order: 2
series_label: "Series · Part 2 of 3"
date: 2026-12-31
math: true
tags: ["habit learning", "KL control", "bounded rationality", "active inference"]
summary: "We revisit our Bayesian habit-learning models (Schwöbel et al., 2021, 2024) through closed-loop KL control. Replacing open-loop policy priors with step-wise action-transition priors avoids enumerating full sequences and gives an exact threshold uniting cognitive precision and overtraining."
description: "Modeling habits and goal-directed control in belief-space KL control via Markovian action-transition priors and recursive soft-min Bellman backups."
---

In [*Balancing Control*](https://doi.org/10.1016/j.jmp.2020.102472) (*Journal of Mathematical Psychology*, 2021), Sarah Schwöbel, Michael Smolka, Stefan Kiebel, and I proposed a single Bayesian model for habitual and goal-directed behavior. In reinforcement learning, flexible goal pursuit and automatic habits are often assigned to separate model-based and model-free systems. Instead, Sarah kept the pure Bethe free energy $$F_\pi$$ from [our 2018 paper](https://doi.org/10.1162/neco_a_01108) without adding a separate Expected Free Energy exploration bonus. She used the same variational objective in later studies on choices and reaction times ([Schwöbel et al., 2024](https://doi.org/10.1371/journal.pcbi.1012228)), cognitive effort in the Stroop task ([Mittenbühler et al., 2024](https://escholarship.org/uc/item/5qs4b625)), and nonparametric context learning ([Hranova et al., 2026](https://doi.org/10.1371/journal.pcbi.1015016)).

In all of these models, habits act as **context-conditioned prior distributions over policies**, $$p(\pi \mid c)$$, learned by accumulating Dirichlet counts over past actions. Minimizing expected policy free energy plus KL divergence from the learned prior gives the posterior policy distribution:

$$
\begin{aligned}
q(\pi \mid c) &\;=\; \arg\min_{q} \Big\{\, \mathbb{E}_{q(\pi)}\big[F_\pi\big] \;+\; D_{\mathrm{KL}}\!\big(q(\pi) \,\big\|\, p(\pi \mid c)\big) \,\Big\} \\
&\;\propto\; p(\pi \mid c)\,\exp\!\big(-F_\pi\big).
\end{aligned}
$$

At this minimum, the variational objective equals the soft minimum $$-\ln \sum_\pi p(\pi \mid c)\,\exp(-F_\pi)$$. In a stable environment, repeated choices sharpen $$p(\pi \mid c)$$ and reduce choice variability. When outcome contingencies change, as in outcome devaluation, extinction, or the two-step task, a large shift in $$F_\pi$$ overrides the habitual prior.

Because $$F_\pi$$ contained no separate epistemic bonus, our 2021 objective was already path-space KL minimization against a learned policy prior. Defining that prior over **open-loop action sequences** $$\pi = (a_0, \dots, a_{T-1}) \in A^T$$ still left two limitations:

1. **Exponential growth in sequence count.** Tracking Dirichlet counts over full action sequences requires $$\lvert A \rvert^T$$ entries per context. Even six moves in a four-action maze require $$4^6 = 4{,}096$$ policies.
2. **No mid-episode feedback planning.** Each policy $$\pi$$ is a fixed sequence rather than a feedback rule. As a result, the agent cannot combine local action habits with closed-loop information gathering inside the same episode.

Reframing active inference as **closed-loop belief-space KL control** ([Kaufmann, 2026](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7504418)) removes both limitations. It also gives an exact rule for when an epistemic detour overrides a habit.

## Habits as Online KL Regularization Against Step-Wise Priors

In stochastic optimal control with bounded processing capacity ([Ortega & Braun, 2013](https://doi.org/10.1098/rspa.2012.0683); [Todorov, 2009](https://doi.org/10.1073/pnas.0710743106); [Kaufmann, 2026](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7504418)), deviating from a default distribution $$q_0$$ carries an information cost of $$1/\beta$$ nats per nat of KL divergence. Instead of placing $$q_0$$ on whole action strings, we can define a **step-wise Markovian action prior** $$q_0(a_t \mid s_t, a_{t-1}, c)$$. Depending on what $$q_0$$ conditions on, this form distinguishes two standard classes of automatic behavior from open-loop sequence chunking:

- **State- and context-cued habits** $$q_0(a_t \mid s_t, c)$$ encode default stimulus-response or location-response biases, such as turning toward a historically rewarded maze arm or responding to flanker and Stroop cues ([Schwöbel et al., 2024](https://doi.org/10.1371/journal.pcbi.1012228); [Mittenbühler et al., 2024](https://escholarship.org/uc/item/5qs4b625)).
- **Action-repetition habits (response stickiness)** $$q_0(a_t \mid a_{t-1}, c)$$ favor repeating or following the previous move $$a_{t-1}$$ regardless of location.
- **Multi-step action chunks and semi-Markov durations.** A plain first-order transition matrix $$q_0(a_t \mid a_{t-1}, c)$$ forces action persistence to follow a geometric duration distribution and drops higher-order action chunks ([Dezfouli & Balleine, 2012](https://doi.org/10.1111/j.1460-9568.2012.08050.x)). In reinforcement learning, temporal abstraction is typically modeled through discrete macro-actions or options ([Sutton, Precup & Singh, 1999](https://doi.org/10.1016/S0004-3702(99)00052-1)). A probabilistic alternative is to augment action states with an implicit duration or phase counter $$u_t = (a_t, z_t)$$, using discrete phase-type transitions ([Johnson & Willsky, 2013](https://www.jmlr.org/papers/volume14/johnson13a/johnson13a.pdf)) and cloned sequence states ([George et al., 2021](https://doi.org/10.1038/s41467-021-22559-5)). I started exploring semi-Markov cognitive graphs for state-space sequence modeling in an early prototype ([`sm-cscg`](https://github.com/dimarkov/sm-cscg)), though that direction remains preliminary. Applying the same representation to action priors $$q_0(u_t \mid u_{t-1}, c)$$ could capture non-geometric dwell times and multi-step routines without $$\lvert A \rvert^T$$ tables. Unlike rigid open-loop scripts, closed-loop KL control could still interrupt such a routine whenever an unexpected observation shifts downstream value.

To focus on action transitions while keeping notation compact, we hold context $$c$$ fixed within an episode and write $$q_0(a_t \mid a_{t-1})$$. The closed-loop objective over belief-feedback policies $$\pi_t(\cdot \mid b_t, a_{t-1})$$ separates into expected task cost and expected control cost:

$$
\begin{aligned}
J_\beta(\pi) &\;=\; \mathbb{E}_{Q_\pi}\!\left[\sum_{t=0}^{T-1} c(s_t, a_t) + V(s_T)\right] \\
&\quad\;+\; \frac{1}{\beta}\,\mathbb{E}_{Q_\pi}\!\left[\sum_{t=0}^{T-1} D_{\mathrm{KL}}\!\Big(\pi_t(\cdot \mid b_t, a_{t-1}) \,\Big\|\, q_0(\cdot \mid a_{t-1})\Big)\right].
\end{aligned}
$$

Here $$c(s_t, a_t)$$ collects per-step movement and state costs, and $$V(s_T)$$ is the terminal goal cost. At unit precision ($$\beta = 1$$), $$J_1(\pi)$$ equals the joint path-space relative entropy $$D_{\mathrm{KL}}(Q_\pi \parallel P_V) - \ln Z$$, where the passive dynamics combine the habitual Markov chain $$q_0(a_t \mid a_{t-1})$$ with environmental transitions $$P(s_{t+1} \mid s_t, a_t)$$.

<figure class="blog-fig">
  <img src="/img/blog/actinf-mpc/fig2_1_backups_and_state_augmentation.svg" alt="Two-panel figure: Panel A compares 2021 open-loop sequence priors of size |A|^T against closed-loop state augmentation (s_t, a_{t-1}) of size (|A|+1)|S|; Panel B compares four finite-beta policy rules on the T-maze across beta from 0.25 to 8.">
  <figcaption><strong>Figure 1 · Markovian habit augmentation and four finite-precision policy rules.</strong> <strong>(A)</strong> Pairing the hidden state \(s_t\) with the previous action \(a_{t-1}\) replaces \(|A|^T\) sequence tables with a state space of size \((|A|+1)|S|\) and adds zero uncertainty to the belief state \(b_t\). <strong>(B)</strong> On the T-maze (\(r = 1.5\), \(c = 0.1\), uniform prior \(q_0\)), four finite-\(\beta\) policy rules that agree as \(\beta \to \infty\) differ substantially at low and moderate \(\beta\).</figcaption>
</figure>

### State Augmentation Without Extra Belief Uncertainty

Making the prior depend on $$a_{t-1}$$ may appear non-Markovian. In [`bethe-mpc`](https://github.com/dimarkov/bethe-mpc) ([`with_action_memory`](https://github.com/dimarkov/bethe-mpc/blob/main/src/bethe_mpc/priors.py#L51-L79)), we restore the Markov property by augmenting the state to $$\tilde{s}_t = (s_t, a_{t-1})$$, with an initial index $$a_{-1} = \varnothing$$ before the first move:

- The state space grows linearly from $$\lvert S \rvert$$ to $$(\lvert A \rvert + 1)\lvert S \rvert$$, independent of the planning horizon $$T$$.
- **Because the agent observes its own actions, $$a_{t-1}$$ adds zero uncertainty to the belief state.** At every node of the belief tree, $$b_t(\tilde{s}_t)$$ is nonzero only on the known previous action $$a_{t-1}$$ (and on any observable location component of $$s_t$$). Every closed-loop POMDP solver therefore runs on the augmented model without modification. This includes exact belief-tree search, shallow lookahead with <span class="term-tip" tabindex="0" data-tip="QMDP (Littman, Cassandra &amp; Kaelbling, 1995): the 'Q-value of the underlying MDP' approximation, which averages each action's fully observable MDP Q-values across the current belief b_t. Because it assumes all remaining state uncertainty resolves after the next step, QMDP gives a full-information lower bound on the true POMDP cost-to-go.">QMDP</span> leaf values ([Littman, Cassandra & Kaelbling, 1995](https://doi.org/10.1016/B978-1-55860-377-6.50052-9)), and point-based $$\alpha$$-vector planners.

Applying Bellman's principle of optimality to $$J_\beta(\pi)$$ replaces the hard minimum at each decision node with a **prior-weighted soft minimum**. Let $$k$$ count the actions remaining, $$a_-$$ denote the remembered previous action, and $$b_{a, o'}$$ denote the posterior belief after taking action $$a$$ and observing $$o'$$. The backward recursion is:

$$
\begin{aligned}
Q_{\beta, k}(b, a) &\;=\; \mathbb{E}_b\big[c(s, a)\big] \;+\; \sum_{o' \in O} P(o' \mid b, a)\,V_{\beta, k-1}(b_{a, o'}, a), \\
V_{\beta, k}(b, a_-) &\;=\; -\frac{1}{\beta}\ln \sum_{a \in A} q_0(a \mid a_-)\,\exp\!\big(-\beta\,Q_{\beta, k}(b, a)\big), \\
\pi_{\beta, k}(a \mid b, a_-) &\;=\; \frac{q_0(a \mid a_-)\,\exp\!\big(-\beta\,Q_{\beta, k}(b, a)\big)}{\sum_{a' \in A} q_0(a' \mid a_-)\,\exp\!\big(-\beta\,Q_{\beta, k}(b, a')\big)}.
\end{aligned}
$$

Notice that $$Q_{\beta, k}(b, a)$$ does not depend on $$a_-$$, because choosing action $$a$$ makes $$a$$ the remembered action at stage $$k - 1$$. At the terminal step, $$V_{\beta, 0}(b, a_-) = \mathbb{E}_b[V(s)]$$ is linear in $$b$$. Because the <span class="term-tip" tabindex="0" data-tip="Proof: f(u) = -(1/β) ln ∑_a q_0(a) exp(-β u_a) is concave (negative log-sum-exp) and monotonically non-decreasing in each coordinate u_a. By induction, when each Q_{β,k}(b, a) is concave in b, the composition V_{β,k}(b, a_-) = f(Q_{β,k}(b, ·)) remains concave in b for every β > 0.">soft-minimum operator preserves concavity</span>, $$V_{\beta, k}(b, a_-)$$ remains concave in the belief $$b$$ for every $$\beta > 0$$. Consequently, DeGroot's value of information stays non-negative at every finite precision.

## Comparing Four Finite-$$\beta$$ Policy Rules

Adding an inverse temperature (precision) $$\beta$$ to a multi-step belief tree requires care. In the deterministic limit ($$\beta \to \infty$$), standard closed-loop rules all reduce to the hard Bellman recursion $$V^*_k(b) = \min_a Q^*_k(b, a)$$. At finite $$\beta$$, four distinct rules appear in the active inference and control literature.

To compare them directly, consider a two-step tree ($$t = 0, 1$$) with action prior $$q_0(a)$$. Taking action $$a_0$$ from initial belief $$b_0$$ incurs expected cost $$c(a_0)$$ and yields observation $$o_1$$ with probability $$p(o_1) = P(o_1 \mid b_0, a_0)$$, updating the belief to $$b_1 = b_{a_0, o_1}$$ with stage-2 action costs $$Q_1(b_1, a_1)$$. All four rules select the first action through the same stage-1 Boltzmann form,

$$
\begin{aligned}
p_{\text{rule}}(a_0 \mid b_0) &\;\propto\; q_0(a_0)\,\exp\!\big(-\beta\,Q_{\text{rule}}(b_0, a_0)\big), \\
Q_{\text{rule}}(b_0, a_0) &\;=\; c(a_0) \;+\; \sum_{o_1 \in O} p(o_1)\,V_{\text{rule}}(b_{a_0, o_1}),
\end{aligned}
$$

and differ only in the stage-2 value $$V_{\text{rule}}(b_1)$$ backed up from each observation branch (**Figure 1B**, evaluated on the T-maze with $$r = 1.5$$, $$c = 0.1$$, and uniform $$q_0(a) = 1/4$$):

1. **Root softmax over hard-min $$Q^*$$** (`dashed orange line with squares`). Applies $$\beta$$ only at $$t = 0$$ while backing up the zero-temperature hard minimum from future steps:

   $$
   V_{\text{hard}}(b_1) \;=\; \min_{a_1 \in A} Q_1(b_1, a_1).
   $$

   At the cue, $$V_{\text{hard}}(b_{\text{cue}}) = -1.40$$ nats, giving $$Q^*(b_0, \cdot) = (0,\, 0.1,\, 0.1,\, -1.3)$$ for $$(\text{Stay}, \text{Left}, \text{Right}, \text{Cue})$$ and **56.6%** cue selection at $$\beta = 1$$.

2. **Sophisticated Inference Boltzmann-average recursion** (`dash-dotted blue line with triangles`, [Friston et al., 2021](https://doi.org/10.1162/neco_a_01351), Eq. 1.11). Backs up the expected cost under the stage-2 softmax policy $$\sigma_\beta$$ without charging its step-wise KL control cost:

   $$
   \begin{aligned}
   \sigma_\beta(a_1 \mid b_1) &\;\propto\; q_0(a_1)\,\exp\!\big(-\beta\,Q_1(b_1, a_1)\big), \\
   V_{\text{SI}}(b_1) &\;=\; \sum_{a_1 \in A} \sigma_\beta(a_1 \mid b_1)\,Q_1(b_1, a_1).
   \end{aligned}
   $$

   At $$\beta = 1$$, $$V_{\text{SI}}(b_{\text{cue}}) = -0.86$$ nats, predicting **43.7%** cue selection.

3. **Recursive soft-min KL control** (`solid yellow line with circles`, Eq. 16 of [Kaufmann, 2026](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7504418); [`node_value` in `priors.py`](https://github.com/dimarkov/bethe-mpc/blob/main/src/bethe_mpc/priors.py#L29-L44) of [`bethe-mpc`](https://github.com/dimarkov/bethe-mpc)). Adds the stage-2 KL control cost to $$V_{\text{SI}}(b_1)$$, yielding the exact soft minimum:

   $$
   \begin{aligned}
   V_{\beta}(b_1) &\;=\; V_{\text{SI}}(b_1) \;+\; \frac{1}{\beta}\,D_{\mathrm{KL}}\!\big(\sigma_\beta(\cdot \mid b_1) \,\big\|\, q_0\big) \\
   &\;=\; -\frac{1}{\beta}\ln \sum_{a_1 \in A} q_0(a_1)\,\exp\!\big(-\beta\,Q_1(b_1, a_1)\big).
   \end{aligned}
   $$

   At $$\beta = 1$$, $$\sigma_1(\cdot \mid b_{\text{cue}})$$ picks the rewarded arm **64.8%** of the time and incurs KL cost, raising $$V_1(b_{\text{cue}})$$ to $$-0.45$$ nats and lowering stage-1 cue selection to **34.1%**.

4. **Whole-tree Gibbs distribution** (`dotted purple line with diamonds`). Defines a single Gibbs distribution $$P_\beta(\pi) \propto q_0(\pi)\,\exp(-\beta\,G_{\mathrm{ctrl}}(\pi))$$ over complete policy trees $$\pi = (a_0, \{a_1(o_1)\})$$ with $$G_{\mathrm{ctrl}}(\pi) = c(a_0) + \sum_{o_1} p(o_1)\,Q_1(b_{a_0, o_1}, a_1(o_1))$$. Summing out the branch actions $$\{a_1(o_1)\}$$ is equivalent to evaluating the soft minimum at a **branch-diluted precision** $$\beta\,p(o_1)$$ instead of $$\beta$$:

   $$
   \begin{aligned}
   V_{\text{tree}}(b_1, o_1) &\;=\; -\frac{1}{\beta\,p(o_1)}\ln \sum_{a_1 \in A} q_0(a_1)\,\exp\!\big(-\beta\,p(o_1)\,Q_1(b_1, a_1)\big) \\
   &\;=\; V_{\beta\,p(o_1)}(b_1).
   \end{aligned}
   $$

   Whenever an informative action splits probability across multiple observations ($$0 < p(o_1) < 1$$, such as $$p(o_1) = 1/2$$ at the cue), whole-tree Gibbs plans as if stage-2 precision will drop to $$\beta\,p(o_1)$$. At $$\beta = 1$$, this raises $$V_{\text{tree}}(b_{\text{cue}}, o_1)$$ to $$-0.22$$ nats, lowering cue selection to **29.1%** and violating dynamic-programming time consistency.

Because $$\min_{a_1} Q_1 \le \mathbb{E}_{\sigma_\beta}[Q_1]$$, $$D_{\mathrm{KL}}(\sigma_\beta \parallel q_0) \ge 0$$, and $$V_{\beta'}(b_1)$$ decreases with precision $$\beta'$$, every informative branch ($$0 < p(o_1) < 1$$) satisfies

$$
V_{\text{hard}}(b_1) \;\le\; V_{\text{SI}}(b_1) \;\le\; V_{\beta}(b_1) \;\le\; V_{\text{tree}}(b_1, o_1),
$$

which explains the vertical ordering of the four curves in **Figure 1B** at every finite $$\beta > 0$$. Among the four rules, only **recursive soft-min KL control** (#3) is <span class="term-tip" tabindex="0" data-tip="Bellman (time) consistency: the future policy assumed when planning at t = 0 matches the policy the agent will actually execute upon reaching t = 1. Without it, the agent contradicts its own plan one step later. For example, Whole-Tree Gibbs (#4) plans at t = 0 as if stage-2 precision will drop to β·p(o₁), then reverts to precision β once o₁ is observed.">Bellman-consistent</span> for $$J_\beta$$ and accounts accurately for both <span class="term-tip" tabindex="0" data-tip="Downstream execution noise: randomness in future choices at finite precision β. Even after visiting the cue and learning where the reward sits, a stage-2 softmax policy σ_β still selects non-rewarded actions with non-zero probability (35.2% at β = 1). Root softmax (#1) ignores this future choice noise by assuming deterministic optimal execution after t = 0.">downstream execution noise</span> and <span class="term-tip" tabindex="0" data-tip="Control effort: the step-wise KL divergence cost (1/β) D_KL(π_t || q₀) paid at future decision nodes to steer choices away from the default prior q₀. Sophisticated Inference (#2) passes up expected action cost under σ_β without charging this KL penalty, underestimating the cost of overriding q₀ after observing the cue.">control effort</span>.

## Habits Against the Epistemic Detour: Exact Threshold and Simulation

How strong must a repetition habit be before it suppresses epistemic foraging? Consider the two-step T-maze ($$r = 1.5$$ nats, move cost $$c = 0.1$$ nats, horizon $$T = 2$$) with a **sticky action-transition prior** $$q_0(a_1 \mid a_0)$$. At $$t = 0$$, the action prior is uniform, $$q_0(a_0) = 1/4$$. At $$t = 1$$, the prior repeats $$a_0$$ with probability $$p_{\text{stay}} = 0.70$$ and assigns $$p_{\text{switch}} = 0.10$$ to each of the three remaining actions.

This prior directly opposes epistemic foraging. Checking the cue **requires an action switch**. The agent must choose `Go Cue` at $$t = 0$$ and then switch to `Go Left` or `Go Right` at $$t = 1$$ after observing the cue. In contrast, staying put (`Stay, Stay`) or committing directly to an arm (`Left, Left`) repeats the first action and pays the smaller prior cost $$-\frac{1}{\beta}\ln p_{\text{stay}}$$.

Using the Bellman-consistent backup from Section 2, we compare three controllers across $$\beta$$ (**Figure 2**, [`run_habits.py`](https://github.com/dimarkov/bethe-mpc/blob/main/experiments/run_habits.py)):

1. **`Soft-min KL, uniform`** (`dashed blue line with squares`). Recursive soft-min KL control (Rule #3, $$V_\beta$$) with a uniform prior $$q_0(a_t) = 1/4$$ at every step. This is the exact yellow curve from **Figure 1B**, included here as a habit-free baseline.
2. **`Soft-min KL, habit`** (`solid yellow line with circles`). The same recursive soft-min backup (Rule #3, $$V_{\beta, k}(b, a_-)$$) with the sticky transition prior $$q_0(a_1 \mid a_0)$$ above, sampling actions stochastically from $$\pi_{\beta, k}(a \mid b, a_-)$$ at every step.
3. **`Deterministic, habit`** (`dotted orange line with triangles`). Restricts $$J_\beta(\pi)$$ to deterministic feedback policies $$\pi_t(a \mid b, a_-) = \delta_{a,\, f(b, a_-)}$$, which turns the step-wise KL divergence into an explicit switching penalty $$-\frac{1}{\beta}\ln q_0(a \mid a_-)$$ added to the step cost ([`prior_as_cost`](https://github.com/dimarkov/bethe-mpc/blob/main/src/bethe_mpc/priors.py#L82-L84) in [`bethe-mpc`](https://github.com/dimarkov/bethe-mpc)). Unlike Rule #1 (`Root softmax`), which backed up $$V_{\text{hard}}$$ under a uniform prior and sampled stochastically at $$t = 0$$, this controller applies hard-min backups and greedy $$\arg\min_a$$ execution at every step:

   $$
   \begin{aligned}
   V^{\text{det}}_k(b, a_-) &\;=\; \min_{a \in A} Q^{\text{det}}_k(b, a, a_-), \\
   Q^{\text{det}}_k(b, a, a_-) &\;=\; \mathbb{E}_b\big[c(s, a)\big] \;-\; \frac{1}{\beta}\ln q_0(a \mid a_-) \\
   &\quad\;+\; \sum_{o' \in O} P(o' \mid b, a)\,V^{\text{det}}_{k-1}(b_{a, o'}, a).
   \end{aligned}
   $$

Because `Deterministic, habit` removes softmax sampling noise while keeping $$1/\beta$$ as the price of deviating from $$q_0$$, its critical precision $$\beta^*$$ has a simple closed form:

- **Inertial habit (`Stay, Stay`):** Physical cost $$0$$, prior cost $$\frac{1}{\beta}(\ln 4 - \ln p_{\text{stay}})$$.
- **Epistemic detour (`Cue`, then rewarded `Arm`):** Physical cost $$2c - r = -1.30$$ nats, prior cost $$\frac{1}{\beta}(\ln 4 - \ln p_{\text{switch}})$$.

The epistemic detour beats staying put whenever $$\beta > \beta^*$$, where $$\beta^*$$ balances net task gain against the log-prior cost of switching:

$$
\begin{aligned}
\beta^* &\;:=\; \frac{\ln(p_{\text{stay}} / p_{\text{switch}})}{r - 2c} \\
&\;=\; \frac{\ln(0.70 / 0.10)}{1.5 - 0.2} \\
&\;=\; \frac{\ln 7}{1.3} \;\approx\; 1.50.
\end{aligned}
$$

<figure class="blog-fig">
  <img src="/img/blog/actinf-mpc/fig2_2_habits_vs_detour.svg" alt="Two-panel plot over 4,000 simulated episodes per beta value (0.5 to 20): Panel A shows cue-first probability and Panel B shows mean episode return for Soft-min KL uniform, Soft-min KL habit (p_stay = 0.70), and Deterministic habit, with vertical threshold at beta* = 1.50.">
  <figcaption><strong>Figure 2 · Habitual repetition versus closed-loop epistemic foraging on the T-maze.</strong> Results across 4,000 simulated episodes per \(\beta \in \{0.5, 1, 2, 5, 10, 20\}\) with sticky prior \(p_{\text{stay}} = 0.70\), \(r = 1.5\), and \(c = 0.1\). <strong>(A)</strong> Fraction of episodes visiting the cue at \(t = 0\) (shaded 95% CI). <strong>(B)</strong> Mean episode return in nats. <code>Deterministic, habit</code> (dotted orange line with triangles) jumps from 0% to 100% cue visits across the threshold \(\beta^* = \ln(7)/1.3 \approx 1.50\) (dashed green vertical line). Relative to <code>Soft-min KL, uniform</code> (dashed blue line with squares), <code>Soft-min KL, habit</code> (solid yellow line with circles) transitions smoothly from random initial sampling and repetition at low \(\beta\) to optimal foraging by \(\beta = 10\), without any explicit curiosity bonus.</figcaption>
</figure>

Across 4,000 simulated episodes per $$\beta$$, **Figure 2** shows how the deterministic threshold shapes both controllers:

- **`Deterministic, habit`** (`dotted orange line with triangles`) stays at the center on **100% of trials** (return $$0.00$$ nats) below $$\beta^* \approx 1.50$$ (at $$\beta = 0.5$$ and $$\beta = 1.0$$). Switching from the cue to the rewarded arm costs $$\frac{\ln 7}{\beta} \ge 1.95$$ nats, which exceeds the $$1.30$$-nat net reward. At $$\beta = 2.0 > 1.50$$, it visits the cue and enters the rewarded arm on **100% of trials**, earning $$+1.30$$ nats.
- **`Soft-min KL, habit`** (`solid yellow line with circles`) draws its first move nearly uniformly from $$q_0(a_0) = 1/4$$ at $$\beta = 0.5$$ (**25.8%** cue visits) and then mostly repeats that move at $$t = 1$$, yielding $$-0.02$$ nats net return. At $$\beta = 2.0$$, the sticky prior suppresses foraging relative to **`Soft-min KL, uniform`** (`dashed blue line with squares`), lowering cue visits from **60.5%** ($$+0.65$$ nats) to **43.5%** ($$+0.34$$ nats). By $$\beta = 10$$, both soft-min controllers reach **100%** optimal foraging ($$+1.30$$ nats).

### Connecting Online Precision $$\beta$$ to Multi-Trial Overtraining

In [Schwöbel et al. (2021)](https://doi.org/10.1016/j.jmp.2020.102472), habits took over across training without changing an external precision parameter $$\beta$$. Instead, $$\beta = 1$$ remained fixed while Dirichlet pseudo-counts accumulated over repeated executions in a stable context. The same inequality governs both mechanisms. Let $$\Delta J_{\text{task}}$$ denote the physical cost saved by the epistemic detour ($$r - 2c$$ against `Stay`, or $$r - c$$ against habitually entering an unverified arm). The detour overrides the habit whenever

$$
\beta\,\Delta J_{\text{task}} \;>\; \ln \frac{q_0(a_{\text{habit}})}{q_0(a_{\text{detour}})}.
$$

Starting from a symmetric Dirichlet prior $$\mathrm{Dir}(\alpha_0, \dots, \alpha_0)$$, executing the habitual transition or location-cued choice $$N$$ times raises its prior ratio to $$\frac{q_0(a_{\text{habit}})}{q_0(a_{\text{detour}})} = 1 + \frac{N}{\alpha_0}$$. At fixed precision $$\beta$$, habit takeover occurs once training repetitions exceed the critical count

$$
N^* \;=\; \alpha_0\,\Big(\exp\!\big(\beta\,\Delta J_{\text{task}}\big) - 1\Big).
$$

Varying $$\beta$$ at fixed $$q_0$$ captures shifts in the marginal price of control ([Mittenbühler et al., 2024](https://escholarship.org/uc/item/5qs4b625)), whereas growing $$N$$ at fixed $$\beta = 1$$ captures classic overtraining and resistance to outcome devaluation ([Schwöbel et al., 2021](https://doi.org/10.1016/j.jmp.2020.102472)).

## Implications for Cognitive and Behavioral Modeling

Viewing contextual control through closed-loop belief-space MPC brings two complementary upgrades to the modeling program of [Schwöbel et al. (2021)](https://doi.org/10.1016/j.jmp.2020.102472), [Schwöbel et al. (2024)](https://doi.org/10.1371/journal.pcbi.1012228), [Mittenbühler et al. (2024)](https://escholarship.org/uc/item/5qs4b625), and [Hranova et al. (2026)](https://doi.org/10.1371/journal.pcbi.1015016). First, evaluating the pure variational objective in closed loop over parameter and context beliefs supplies value-weighted DeGroot exploration ([Part 1](/blog/active-inference-mpc-part-1-bandits/)). This directly addresses the bandit arm under-exploration and excess context creation noted in the Limitations of [Hranova et al. (2026)](https://doi.org/10.1371/journal.pcbi.1015016), without adding a separate Shannon EFE bonus. Second, replacing sequence priors $$p(\pi \mid c)$$ with step-wise priors $$q_0(a_t \mid s_t, a_{t-1}, c)$$ scales contextual habit learning and action-to-context inference to multi-step tasks:

1. **Tractable fitting on long-horizon behavioral tasks.** Behavioral fitting packages such as [`pybefit`](https://github.com/dimarkov/pybefit) no longer need to enumerate or prune $$\lvert A \rvert^T$$ action sequences across trials. Updating Dirichlet counts on $$q_0(a_t \mid a_{t-1}, c)$$ scales as $$\mathcal{O}(\lvert A \rvert^2)$$, independent of the planning horizon $$T$$. Point-based POMDP value approximations, which we introduce in **Part 3**, also extend directly to this soft-min backup ([`pbvi.py`](https://github.com/dimarkov/bethe-mpc/blob/main/src/bethe_mpc/pbvi.py#L31-L53) in [`bethe-mpc`](https://github.com/dimarkov/bethe-mpc)).
2. **Separating cognitive effort from $$\beta$$ and causal models of deadlines.** In $$J_\beta(\pi)$$, **realized cognitive effort** on step $$t$$ is the divergence $$D_{\mathrm{KL}}(\pi_t \parallel q_0)$$ in nats, whereas $$1/\beta$$ is the **marginal price per nat of effort** (making $$\beta$$ the inverse price of control, not effort itself). On congruent trials where $$q_0$$ already favors the best action, $$D_{\mathrm{KL}}(\pi_t \parallel q_0)$$ stays small even at large $$\beta$$. Because $$J_\beta(\pi)$$ contains no explicit clock, linking $$\beta$$ to reaction times or a response deadline $$d$$ requires a causal model of how deliberation unfolds in time:
   - **Bounded information rate.** Suppose deliberation moves the policy away from $$q_0$$ at physical rate $$C$$ (nats/s), requiring duration $$\tau = \frac{1}{C} D_{\mathrm{KL}}(\pi_t \parallel q_0)$$ after non-decision delay $$t_0$$ ([Ortega & Braun, 2013](https://doi.org/10.1098/rspa.2012.0683)). Under free response with time cost $$c_{\text{time}}$$ per second, paying $$c_{\text{time}}\,\tau$$ yields $$J_\beta$$ with $$\beta = C / c_{\text{time}}$$, so higher urgency causally lowers $$\beta$$. Under a hard deadline $$t_0 + \tau \le d$$, feasible effort is capped at $$D_{\mathrm{KL}}(\pi_t \parallel q_0) \le C(d - t_0)$$. Here $$1/\beta_{\text{eff}}(d, b)$$ arises as a trial-dependent Lagrange multiplier that binds on high-conflict trials and drives $$\pi_t \to q_0$$ as $$d \to t_0$$.
   - **Decision thresholds versus truncated prior sampling.** In drift-diffusion accumulators, speed instructions lower the decision bound $$B$$, directly reducing the value slope $$\beta = 2B/\sigma^2$$ ([Bogacz et al., 2006](https://doi.org/10.1037/0033-295X.113.4.700)). By contrast, in the MCMC model of [Schwöbel et al. (2024)](https://doi.org/10.1371/journal.pcbi.1012228), target precision $$\beta = 1$$ stays fixed while a tight deadline truncates sequential proposals drawn from $$q_0$$, producing a finite-sample mixture between $$q_0$$ and $$\pi_1$$ rather than an exponential re-scaling of $$\beta$$.
3. **Experimental identifiability of precision $$\beta$$ versus the habitual prior $$q_0$$.** Observed choices depend on both the habitual prior $$q_0$$ and precision $$\beta$$. For any two actions $$a$$ and $$a'$$, the soft-min policy obeys the log-odds relation

   $$
   \ln \frac{\pi_\beta(a \mid b, a_-)}{\pi_\beta(a' \mid b, a_-)} \;=\; \underbrace{\ln \frac{q_0(a \mid a_-)}{q_0(a' \mid a_-)}}_{\text{habit intercept}} \;-\; \underbrace{\beta}_{\text{slope}}\,\big(Q_\beta(b, a) - Q_\beta(b, a')\big).
   $$

   In a stationary task where the habitual choice is also the highest-reward choice, $$q_0$$ and $$\beta$$ are confounded because increasing either one reduces choice variability. Even a single outcome-devaluation test identifies only the ratio $$\frac{1}{\beta}\ln[q_0(a_{\text{habit}})/q_0(a_{\text{alt}})]$$ relative to $$\Delta Q$$. Separating the two parameters experimentally requires orthogonal manipulations of the intercept and the slope:
   - **Factorial variation of repetition history and reward stakes.** Train habits across controlled repetition counts $$N$$ while holding reward equal, as in value-free repetition designs ([Miller, Shenhav & Ludvig, 2019](https://doi.org/10.1037/rev0000120)), and vary goal reward $$r$$ across probe trials (including neutral contexts where $$q_0$$ is uniform). Varying $$r$$ identifies the value slope $$\beta$$, while varying $$N$$ shifts the indifference intercept.
   - **Within-subject urgency, deadlines, and reaction times.** Manipulating free-response urgency (time cost $$c_{\text{time}}$$) shifts $$\beta = C / c_{\text{time}}$$ across blocks while holding $$q_0$$ fixed. Very short forced deadlines ($$d \to t_0$$; [Hardwick et al., 2019](https://doi.org/10.1038/s41562-019-0725-0)) read out $$q_0$$ directly through action slips under all three time models above, while joint choice and reaction-time distributions ([Schwöbel et al., 2024](https://doi.org/10.1371/journal.pcbi.1012228)) help distinguish smooth $$\beta$$ shifts from hard capacity caps or truncated MCMC sampling.

### Open Empirical Question: Do Humans Plan With Rule #3?

Mathematically, recursive soft-min KL control (Rule #3, $$V_\beta$$) is the unique Bellman-consistent solution of $$J_\beta$$. Empirically, whether human sequential planning follows Rule #3 rather than Rules #1, #2, or #4 **remains an open question**. Most human habit and cognitive-control studies ([Hardwick et al., 2019](https://doi.org/10.1038/s41562-019-0725-0); [Schwöbel et al., 2024](https://doi.org/10.1371/journal.pcbi.1012228); [Mittenbühler et al., 2024](https://escholarship.org/uc/item/5qs4b625); [Hranova et al., 2026](https://doi.org/10.1371/journal.pcbi.1015016)) test single-step choices ($$T = 1$$), where all four rules collapse to the same one-step softmax. Conversely, multi-step planning benchmarks such as the two-step task ([Daw et al., 2011](https://doi.org/10.1016/j.neuron.2011.02.027)) are typically fit using Rule #1 (`Root softmax` over hard-max values) without testing how downstream choice noise and control effort affect stage-1 information seeking.

Establishing direct behavioral evidence for Rule #3 requires a two-stage cue-seeking experiment (stage 1: pay a small cost to inspect a cue versus take a safe baseline, stage 2: execute the cued action) with three targeted manipulations:

- **Signaled stage-2 urgency or execution noise (separates #1 from #2 and #3).** Announce before stage 1 whether stage 2 will carry high speed urgency (high time cost $$c_{\text{time}}$$) or noisy response execution, while keeping stage-1 deliberation unhurried. Rule #1 ($$V_{\text{hard}}$$) predicts unchanged stage-1 cue seeking, whereas Rules #2 and #3 predict reduced cue seeking when participants anticipate lower effective stage-2 precision.
- **Stage-2 habit conflict or choice-set size at high accuracy (separates #2 from #3).** Pair the cued stage-2 target with an opposing habit $$q_0$$, or embed it among $$K = 8$$ rather than $$K = 2$$ uniform options (raising $$D_{\mathrm{KL}}(\sigma_\beta \parallel q_0) \approx \ln K$$), in a regime where stage-2 accuracy remains near ceiling. Rule #2 ($$V_{\text{SI}}$$) depends only on expected stage-2 payout and predicts almost no change, whereas Rule #3 ($$V_\beta$$) predicts lower stage-1 cue seeking whenever stage 2 demands greater control effort.
- **Cue branching multiplicity at matched stage-2 difficulty (separates #3 from #4).** Compare a 2-state cue ($$p(o_1) = 1/2$$) against an 8-state cue ($$p(o_1) = 1/8$$) where every cue message indicates one target among the same 8 stage-2 buttons. Rule #3 ($$V_\beta$$) predicts invariant cue seeking across branching factors, whereas Rule #4 ($$V_{\beta\,p(o_1)}$$) predicts a sharp drop for the 8-state cue.

{% assign p3 = site.posts | where: "url", "/blog/active-inference-mpc-part-3-message-passing/" | first %}
In {% if p3 %}**[Part 3]({{ p3.url }})**{% else %}**Part 3** *(forthcoming)*{% endif %}, we examine the message-passing algorithms behind this closed-loop backup. We show why single-chain sum-product belief propagation misses dual control under partial observability, and how separating forward filtering from backward value approximations keeps multi-step belief-space MPC fast.

## References

- Bogacz, R., Brown, E., Moehlis, J., Holmes, P., & Cohen, J. D. (2006). [The physics of optimal decision making: A formal analysis of models of performance in two-alternative forced-choice tasks](https://doi.org/10.1037/0033-295X.113.4.700). *Psychological Review*, 113(4), 700–765.
- Daw, N. D., Gershman, S. J., Seymour, B., Dayan, P., & Dolan, R. J. (2011). [Model-based influences on humans' choices and striatal prediction errors](https://doi.org/10.1016/j.neuron.2011.02.027). *Neuron*, 69(6), 1204–1215.
- Dezfouli, A., & Balleine, B. W. (2012). [Habits, action sequences and reinforcement learning](https://doi.org/10.1111/j.1460-9568.2012.08050.x). *European Journal of Neuroscience*, 35(7), 1036–1051.
- Friston, K., Da Costa, L., Hafner, D., Hesp, C., & Parr, T. (2021). [Sophisticated inference](https://doi.org/10.1162/neco_a_01351). *Neural Computation*, 33(3), 713–763.
- George, D., Rikhye, R. V., Gothoskar, N., Guntupalli, J. S., Dedieu, A., & Lázaro-Gredilla, M. (2021). [Clone-structured graph representations enable flexible learning and vicarious evaluation of cognitive maps](https://doi.org/10.1038/s41467-021-22559-5). *Nature Communications*, 12, 2392.
- Hardwick, R. M., Forrence, A. D., Krakauer, J. W., & Haith, A. M. (2019). [Time-dependent competition between goal-directed and habitual response preparation](https://doi.org/10.1038/s41562-019-0725-0). *Nature Human Behaviour*, 3(12), 1252–1262.
- Hranova, S., Kiebel, S. J., Smolka, M. N., & Schwöbel, S. (2026). [Nonparametric Bayesian contextual control: Integrating automatisation and prior knowledge for stable adaptive behaviour](https://doi.org/10.1371/journal.pcbi.1015016). *PLOS Computational Biology*, 22(12), e1015016.
- Johnson, M. J., & Willsky, A. S. (2013). [Bayesian nonparametric hidden semi-Markov models](https://www.jmlr.org/papers/volume14/johnson13a/johnson13a.pdf). *Journal of Machine Learning Research*, 14, 673–701.
- Kaufmann, R. (2026). [*Active Inference is Optimal Control*](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7504418). SSRN 7504418.
- Littman, M. L., Cassandra, A. R., & Kaelbling, L. P. (1995). [Learning policies for partially observable environments: Scaling up](https://doi.org/10.1016/B978-1-55860-377-6.50052-9). *Machine Learning Proceedings 1995 (ICML)*, 362–370.
- Miller, K. J., Shenhav, A., & Ludvig, E. A. (2019). [Habits without values](https://doi.org/10.1037/rev0000120). *Psychological Review*, 126(2), 292–311.
- Mittenbühler, M., Schwöbel, S., Dignath, D., Kiebel, S. J., & Butz, M. V. (2024). [A rational trade-off between the costs and benefits of automatic and controlled processing](https://escholarship.org/uc/item/5qs4b625). *Proceedings of the Annual Meeting of the Cognitive Science Society*, 46, 473–480.
- Ortega, P. A., & Braun, D. A. (2013). [Thermodynamics as a theory of decision-making with information-processing costs](https://doi.org/10.1098/rspa.2012.0683). *Proceedings of the Royal Society A*, 469(2153), 20120683.
- Schwöbel, S., Kiebel, S. J., & Marković, D. (2018). [Active inference, belief propagation, and the Bethe approximation](https://doi.org/10.1162/neco_a_01108). *Neural Computation*, 30(9), 2530–2567.
- Schwöbel, S., Marković, D., Smolka, M. N., & Kiebel, S. J. (2021). [Balancing control: A Bayesian interpretation of habitual and goal-directed behavior](https://doi.org/10.1016/j.jmp.2020.102472). *Journal of Mathematical Psychology*, 100, 102472.
- Schwöbel, S., Marković, D., Smolka, M. N., & Kiebel, S. J. (2024). [Joint modeling of choices and reaction times based on Bayesian contextual behavioral control](https://doi.org/10.1371/journal.pcbi.1012228). *PLOS Computational Biology*, 20(7), e1012228.
- Sutton, R. S., Precup, D., & Singh, S. (1999). [Between MDPs and semi-MDPs: A framework for temporal abstraction in reinforcement learning](https://doi.org/10.1016/S0004-3702(99)00052-1). *Artificial Intelligence*, 112(1–2), 181–211.
- Todorov, E. (2009). [Efficient computation of optimal actions](https://doi.org/10.1073/pnas.0710743106). *PNAS*, 106(28), 11478–11483.
