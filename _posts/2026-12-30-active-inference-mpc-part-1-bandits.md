---
layout: post
title: "Active Inference as Optimal Control (Part 1): Rethinking Exploration in Multi-Armed Bandits"
short_title: "Part 1 · Multi-Armed Bandits & DeGroot EVSI"
series: "actinf-mpc"
series_order: 1
series_label: "Series · Part 1 of 3"
date: 2026-12-30
math: true
tags: ["multi-armed bandits", "exploration", "DeGroot uncertainty", "expected free energy"]
summary: "We revisit Marković, Stojić, Schwöbel & Kiebel (2021) through closed-loop KL control. Replacing one-step Shannon information gain with DeGroot's Expected Value of Sample Information explains both our stationary and switching results while removing distraction from unrewarded cues."
description: "Replacing unweighted Shannon parameter novelty with open-ended DeGroot Expected Value of Sample Information (EVSI) in Bayesian multi-armed bandits."
---

In 2021, Hrvoje Stojić, Sarah Schwöbel, Stefan Kiebel, and I evaluated discrete active inference on multi-armed bandits ([*Neural Networks*, 2021](https://doi.org/10.1016/j.neunet.2021.08.018); [arXiv:2101.08699](https://arxiv.org/abs/2101.08699); code [`aibandits`](https://github.com/dimarkov/aibandits)). We compared it against [Bayesian Upper Confidence Bound (Bayes-UCB)](https://proceedings.mlr.press/v22/kaufmann12.html) and Optimistic Thompson Sampling on open-ended stationary and dynamic switching tasks.

Our simulations showed a clear contrast:

1. **Stationary bandits.** Active inference was not asymptotically efficient. Even with greedy action selection $$a_t = \arg\min_a G_t(a)$$ and a fixed preference weight $$\lambda$$, minimizing one-step Expected Free Energy (EFE) failed to maintain logarithmic $$\ln t$$ regret. Softmax action sampling $$q(a_t) \propto \exp(-\gamma G_t(a_t))$$ at fixed precision $$\gamma$$ added further linear regret.
2. **Dynamic switching bandits.** Active inference outperformed both baselines. It adapted faster to abrupt reward changes and achieved a lower regret rate across different arm counts and switch rates.

At the time, we traced both behaviors to active inference's information-gain bonus, which weights parameter uncertainty by a fixed constant $$1/\lambda$$. Rafael Kaufmann's [*Active Inference is Optimal Control* (2026)](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7504418) provides a deeper explanation. In optimal control, a bandit with unknown reward probabilities $$\boldsymbol{\theta} = (\theta_1, \dots, \theta_K)$$ is a belief-state Markov decision process whose state at trial $$t$$ is the posterior $$b_t(\boldsymbol{\theta})$$. Evaluating the KL control objective **in closed loop** replaces unweighted **Shannon information gain** with **[DeGroot's (1962)](https://doi.org/10.1214/aoms/1177704567) Expected Value of Sample Information (EVSI)**. This substitution explains both of our 2021 findings and removes sensitivity to unrewarded distractors.

## Why One-Step Active Inference Used Shannon Information Gain

Consider an open-ended $$K$$-armed Bernoulli bandit where the total number of trials is unknown to the agent. Pulling arm $$a \in \{1, \dots, K\}$$ at trial $$t = 1, 2, \dots$$ returns a binary outcome $$o_t \in \{0, 1\}$$ with unknown reward probability $$\theta_a$$. The agent tracks each arm with an independent Beta posterior $$b_t(\theta_a) = \mathrm{Beta}(\alpha_{t,a}, \beta_{t,a})$$, which has mean $$\hat{\mu}_{t,a} = \frac{\alpha_{t,a}}{\alpha_{t,a} + \beta_{t,a}}$$ and sample count $$n_{t,a} = \alpha_{t,a} + \beta_{t,a}$$.

Standard discrete active inference evaluates each arm **one step ahead** ([Friston et al., 2016](https://doi.org/10.1016/j.neubiorev.2016.06.022); [Marković et al., 2021](https://doi.org/10.1016/j.neunet.2021.08.018)). Preferences over outcomes follow a Bernoulli distribution $$\bar{p}(o_t)$$ that favors reward over non-reward ($$\bar{p}(1) > \bar{p}(0)$$). Outcome cost is measured by preference surprisal $$V(o_t) = -\ln \bar{p}(o_t) > 0$$. A reward incurs baseline cost $$V(1) = -\ln \bar{p}(1)$$, and a missed reward incurs $$V(0) = -\ln \bar{p}(0) = V(1) + \lambda$$. Here $$\lambda = \ln[\bar{p}(1)/\bar{p}(0)] > 0$$ is the **missed-reward penalty** in nats:

$$
V(o_t) \;=\; V(1) + \lambda\,(1 - o_t).
$$

An arm with zero expected reward ($$\hat{\mu}_{t,a} = 0$$) has maximum expected cost $$V(1) + \lambda$$. An arm with guaranteed reward ($$\hat{\mu}_{t,a} = 1$$) has cost $$V(1)$$. Subtracting one-step **Shannon parameter information gain** from this expected cost gives one-step Expected Free Energy:

$$
G_1(a) \;=\; V(1) + \lambda\,(1 - \hat{\mu}_{t,a}) \;-\; \underbrace{\Big(H\!\big[\mathrm{Bern}(\hat{\mu}_{t,a})\big] - \mathbb{E}_{\theta_a \sim b_t}\!\big[H[\mathrm{Bern}(\theta_a)]\big]\Big)}_{I(\theta_a;\, o_t \mid a_t = a)}.
$$

The conditional entropy above has the exact closed form $$\mathbb{E}[H[\mathrm{Bern}(\theta_a)]] = \psi(n_{t,a} + 1) - \hat{\mu}_{t,a}\psi(\alpha_{t,a} + 1) - (1 - \hat{\mu}_{t,a})\psi(\beta_{t,a} + 1)$$, where $$\psi$$ is the digamma function. Dropping the constant $$V(1) + \lambda$$ and expanding $$\psi$$ for large counts $$n_{t,a}$$ gives the approximate active inference (`A-AI`) rule from our 2021 study:

$$
a_t \;=\; \arg\max_{a} \left[\,\lambda\,\hat{\mu}_{t,a} + \frac{1}{2 n_{t,a}}\,\right].
$$

Under this rule, the agent pulls an arm until its bonus $$\frac{1}{2 n_{t,a}}$$ drops below $$\lambda(\hat{\mu}^*_t - \hat{\mu}_{t,a})$$, where $$\hat{\mu}^*_t = \max_j \hat{\mu}_{t,j}$$. For a suboptimal arm in a pure Bernoulli bandit, stopping after $$n_a \approx \frac{1}{2\lambda(\theta^* - \theta_a)}$$ pulls causes only bounded regret. When the bandit has few arms with well-separated reward probabilities, this rule finds the best arm on most runs.

Two problems appear when we add more arms or include non-reward observations:

1. **Incomplete learning across an ensemble of stationary runs.** Neither $$\hat{\mu}_{t,a}$$ nor $$\frac{1}{2 n_{t,a}}$$ changes while arm $$a$$ sits unpulled. By contrast, UCB's $$\sqrt{(\ln t)/n_{t,a}}$$ bonus and Bayes-UCB's $$1 - 1/t$$ quantile grow with elapsed trials $$t$$. Suppose the optimal arm $$a^*$$ starts with an unlucky streak of losses. Its score $$\lambda\,\hat{\mu}_{t,a^*} + \frac{1}{2 n_{t,a^*}}$$ can fall below the true score $$\lambda\,\theta_j$$ of a suboptimal arm $$j$$. Once the agent settles on arm $$j$$, it never revisits $$a^*$$ (**incomplete learning**; [Rothschild, 1974](https://doi.org/10.1016/0022-0531(74)90066-0); [Brezzi & Lai, 2002](https://doi.org/10.1016/S0165-1889(01)00028-8)). With few well-separated arms, the stuck probability $$p_{\text{stuck}}$$ is very small. As the arm count $$K$$ grows and the reward gap $$\Delta = \theta^* - \theta_j$$ shrinks, $$p_{\text{stuck}} > 0$$ increases substantially. Averaged across many bandit runs, that stuck fraction produces **linear asymptotic regret** $$\mathbb{E}[R_t] \ge p_{\text{stuck}}\,\Delta\,t$$ instead of $$\mathcal{O}(\ln t)$$ (Fig. 3 and Fig. S1 of [Marković et al., 2021](https://doi.org/10.1016/j.neunet.2021.08.018)). Decaying $$\lambda_t$$ over time does not restore logarithmic efficiency either. Because $$\frac{1}{2 n_{t,a}}$$ ignores posterior mass above $$\hat{\mu}^*_t$$, stopping at $$\frac{1}{2\lambda_t n_{t,a}} \approx \Delta$$ scales pull counts as $$\Delta^{-1}$$ instead of the [Lai–Robbins (1985)](https://doi.org/10.1016/0196-8858(85)90002-8) rate $$\frac{\ln t}{2\Delta^2}$$.
2. **Task-irrelevant parameter uncertainty ("Noisy TVs").** In a pure Bernoulli bandit, each arm has a single scalar parameter $$\theta_a$$, so initial exploration finishes in a few pulls. Now suppose each pull of arm $$a$$ returns both a binary reward $$r_t \in \{0, 1\} \sim \mathrm{Bern}(\theta_a)$$ and an unrewarded display symbol $$c_t \in \{1, \dots, M_a\} \sim \mathrm{Cat}(\boldsymbol{\phi}_a)$$, such as a random image on a slot machine screen. With an independent Dirichlet prior $$\boldsymbol{\phi}_a \sim \mathrm{Dir}(1, \dots, 1)$$, one-step Shannon information gain sums both parameter terms:

   $$
   \begin{aligned}
   I(\theta_a, \boldsymbol{\phi}_a;\, r_t, c_t \mid a_t = a) &\;=\; I(\theta_a;\, r_t \mid a) \;+\; I(\boldsymbol{\phi}_a;\, c_t \mid a) \\
   &\;\approx\; \frac{1}{2 n_{t,a}} \;+\; \frac{M_a - 1}{2(M_a + n_{\text{pulls},a})}.
   \end{aligned}
   $$

   Consider a zero-reward arm ($$\theta_a = 0$$) that flashes one of $$M$$ random symbols on each pull. Its $$M - 1$$ free categorical parameters raise initial information gain by $$M - 1$$. Greedy selection $$a_t = \arg\min_a G_1(a)$$ then pulls this unrewarded arm for roughly $$\frac{M - 1}{2\lambda\,\hat{\mu}^*_t} - M$$ trials purely to learn the symbol frequencies.

## DeGroot Uncertainty vs. Shannon Entropy on the Belief Simplex

Why does closed-loop optimal control explore without a separate Shannon bonus? Suppose an agent holds belief $$b(s)$$ over a hidden state $$s \in S$$ and must choose a continuation action $$a' \in A'$$ with state-dependent cost $$V_{a'}(s)$$ ([DeGroot, 1962](https://doi.org/10.1214/aoms/1177704567); [Howard, 1966](https://doi.org/10.1109/tssc.1966.300074); [Kaufmann, 2026, Prop. 2](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7504418)). Both **DeGroot uncertainty** $$H_V[b]$$ and **Shannon entropy** $$H[b]$$ measure the expected extra cost of acting under belief $$b$$ rather than knowing $$s$$. They differ only in what counts as an action:

$$
\begin{aligned}
H_V[b] &\;=\; \underbrace{\min_{a' \in A'} \mathbb{E}_{s \sim b}\big[V_{a'}(s)\big]}_{J(b),\;\text{cost under belief }b} \;-\; \underbrace{\mathbb{E}_{s \sim b}\!\Big[\min_{a' \in A'} V_{a'}(s)\Big]}_{\text{full-information oracle cost}} \;\ge\; 0, \\
H[b]   &\;=\; \min_{q' \in \Delta(S)} \mathbb{E}_{s \sim b}\big[-\ln q'(s)\big] \;-\; \underbrace{\mathbb{E}_{s \sim b}\!\Big[\min_{q' \in \Delta(S)} (-\ln q'(s))\Big]}_{=\,0\text{ at point mass }q' = \delta_s}.
\end{aligned}
$$

<figure class="blog-fig">
  <img src="/img/blog/actinf-mpc/fig1_1_degroot_vs_shannon.svg" alt="Two-panel plot: Panel A shows linear expected-cost lines for Go Left, Go Right, and Stay forming a concave lower envelope J(b) whose height above the -1.40 oracle line defines DeGroot uncertainty H_V[b]. Panel B compares the kinked tent of DeGroot uncertainty against smooth binary Shannon entropy and the ln 16 = 2.77 Shannon entropy of a zero-reward Noisy-TV distractor.">
  <figcaption><strong>Figure 1 · Geometric contrast between DeGroot uncertainty and Shannon entropy.</strong> <strong>(A)</strong> Each physical continuation action \(a' \in \{\text{Go Left}, \text{Go Right}, \text{Stay}\}\) defines a linear expected cost \(\mathbb{E}_b[V_{a'}]\) across belief \(b = P(\text{Left rewarded}) \in [0, 1]\). Their pointwise minimum is the concave cost-to-go envelope \(J(b)\) (solid yellow). Its height above the full-information oracle baseline \(\mathbb{E}_b[\min_{a'} V_{a'}] = -1.40\) (green dashed) is DeGroot uncertainty \(H_V[b]\). <strong>(B)</strong> Shannon entropy \(H[b]\) (orange dashed) scores density estimation over \(\Delta(S)\) and assigns \(\ln 16 \approx 2.77\) nats to a uniform 16-state Noisy TV \(b_{\mathrm{TV}}\) (red dash-dot). DeGroot uncertainty bends only at physical decision boundaries and equals zero (\(H_V[b_{\mathrm{TV}}] = 0\), green dotted) on task-irrelevant variables.</figcaption>
</figure>

**Figure 1** compares both measures on a binary state $$s \in \{\text{Left}, \text{Right}\}$$ with belief $$b = P(s = \text{Left}) \in [0, 1]$$. We use the stage-2 actions of the T-maze from the [Overview](/blog/active-inference-as-mpc-overview/), with goal reward $$r = 1.5$$ nats and move cost $$c = 0.1$$ nats. `Go Left` has expected cost $$0.1 - 1.5b + 1.5(1 - b) = 1.6 - 3b$$, `Go Right` has cost $$-1.4 + 3b$$, and `Stay` has cost $$0$$ (Figure 1A). Their pointwise minimum forms the concave cost-to-go envelope $$J(b)$$ (solid yellow). The optimal action switches at $$b = 7/15 \approx 0.47$$ (`Go Right` to `Stay`) and $$b = 8/15 \approx 0.53$$ (`Stay` to `Go Left`). An oracle that knows $$s$$ always enters the rewarded arm for net cost $$-r + c = -1.40$$ nats. The gap $$H_V[b] = J(b) - (-1.40)$$ therefore measures how much uncertainty costs the controller, peaking at $$H_V[0.5] = 1.40$$ nats.

Figure 1B highlights two differences between $$H_V[b]$$ and $$H[b]$$:

- **Shannon entropy** scores probability forecasts $$q' \in \Delta(S)$$ under log loss $$-\ln q'(s)$$. It curves smoothly across $$[0, 1]$$ and assigns $$\ln 16 \approx 2.77$$ nats to a uniform 16-state Noisy-TV variable $$s_{\mathrm{TV}}$$ that pays zero reward.
- **DeGroot uncertainty** optimizes over physical actions $$A'$$ under task cost $$V$$. Its curvature sits exclusively at the decision boundaries where new evidence can change the chosen action. Any variable $$s_{\mathrm{TV}}$$ that does not affect continuation costs has $$H_V[b_{\mathrm{TV}}] = 0$$.

## Deriving $$G_{\mathrm{CL}}(a)$$ Step by Step: How EVPI Relates to EVSI

We start from the closed-loop decomposition $$G_{\mathrm{CL}}(a) = G_{\mathrm{OL}}(a) - I_V$$ derived in the [Overview](/blog/active-inference-as-mpc-overview/), keeping the cost convention of $$G_1(a)$$ where lower values are better:

$$
\begin{aligned}
G_{\mathrm{CL}}(a) &\;=\; G_{\mathrm{OL}}(a) \;-\; I_V(\boldsymbol{\theta}, \boldsymbol{\phi};\, o_t \mid a_t = a), \\
I_V(\boldsymbol{\theta}, \boldsymbol{\phi};\, o_t \mid a_t = a) &\;=\; H_V[b_t] \;-\; \mathbb{E}_{o_t}\!\big[H_V[b_{t+1}(o_t)]\big] \;\ge\; 0.
\end{aligned}
$$

Here **EVPI** and **EVSI** relate to each other in the same way as **Shannon entropy** $$H[b_t]$$ and **Shannon information gain** $$I = H[b_t] - \mathbb{E}_{o_t}[H[b_{t+1}(o_t)]]$$:

- **EVPI (Expected Value of *Perfect* Information)** equals **DeGroot uncertainty** $$H_V[b_t]$$. It is the extra continuation cost of acting under belief $$b_t$$ compared with knowing all hidden parameters.
- **EVSI (Expected Value of *Sample* Information)** equals **DeGroot information gain** $$I_V = H_V[b_t] - \mathbb{E}_{o_t}[H_V[b_{t+1}(o_t)]]$$. It is the expected drop in $$H_V$$, and equivalently in continuation cost $$J(b)$$, after observing one sample $$o_t = (r_t, c_t)$$ from arm $$a$$.

We now evaluate each term over a continuation window of $$\tau$$ future pulls using the preference cost $$V(r_t) = V(1) + \lambda\,(1 - r_t)$$:

1. **Immediate outcome cost and continuation cost-to-go $$J(b)$$.** Pulling arm $$a$$ at trial $$t$$ has expected cost $$\mathbb{E}_{b_t}[V(r_t) \mid a] = V(1) + \lambda\,(1 - \hat{\mu}_{t,a}) > 0$$. An arm with $$\hat{\mu}_{t,a} = 0$$ pays the full penalty $$\lambda$$, while an arm with $$\hat{\mu}_{t,a} = 1$$ pays zero penalty. Committing to a continuation arm $$a' \in \{1, \dots, K\}$$ for $$\tau$$ future pulls has parameter-conditional cost $$V_{a'}(\boldsymbol{\theta}) = \tau\,V(1) + \tau\,\lambda\,(1 - \theta_{a'})$$. Minimizing expected cost under belief $$b$$ gives

   $$
   \begin{aligned}
   J(b) &\;=\; \min_{a'} \mathbb{E}_{\boldsymbol{\theta} \sim b}\big[V_{a'}(\boldsymbol{\theta})\big] \\
   &\;=\; \tau\,V(1) + \tau\,\lambda\,\Big(1 - \max_{a'} \hat{\mu}_{a'}(b)\Big).
   \end{aligned}
   $$

2. **Open-loop pragmatic risk $$G_{\mathrm{OL}}(a)$$.** Choosing the continuation arm $$a'$$ *before* observing $$o_t$$ evaluates $$J$$ at the current belief $$b_t$$:

   $$
   \begin{aligned}
   G_{\mathrm{OL}}(a) &\;=\; \mathbb{E}_{b_t}[V(r_t) \mid a] + J(b_t) \\
   &\;=\; (1 + \tau)\,V(1) + \lambda\,\Big[(1 - \hat{\mu}_{t,a}) + \tau\,(1 - \hat{\mu}^*_t)\Big].
   \end{aligned}
   $$

   The term $$\tau\,(1 - \hat{\mu}^*_t)$$ does not depend on $$a$$, so minimizing $$G_{\mathrm{OL}}(a)$$ reduces to greedy exploitation of $$\hat{\mu}_{t,a}$$. Moreover, the display parameters $$\boldsymbol{\phi}_a$$ do not appear in $$J(b)$$. Observing a Noisy-TV symbol $$c_t$$ leaves $$J$$ unchanged and gives $$I_V(\boldsymbol{\phi}_a; c_t \mid a) = 0$$.

3. **From one-step EVSI $$I_V^{\text{1-step}}$$ to $$m$$-step EVSI $$I_V^{m\text{-step}}$$ and its $$m \to \infty$$ limit.** Let $$\mu_{-a}^* = \max_{j \neq a} \hat{\mu}_{t,j}$$ denote the best competing mean outside arm $$a$$. Substituting $$J(b)$$ into $$I_V = J(b_t) - \mathbb{E}_{r_t}[J(b_{t+1}(r_t))]$$ cancels $$\tau\,V(1)$$ and factors out $$\tau\,\lambda$$. This gives the one-sample EVSI, also known as the one-step Knowledge Gradient ([Frazier, Powell & Dayanik, 2008](https://doi.org/10.1137/070693424)):

   $$
   I_V^{\text{1-step}}(\theta_a;\, r_t \mid a) \;=\; \tau\,\lambda\,\Big(\mathbb{E}_{r_t}\!\big[\max(\mu_{-a}^*,\, \hat{\mu}_{t+1,a}(r_t))\big] - \max(\mu_{-a}^*,\, \hat{\mu}_{t,a})\Big).
   $$

   For binary outcomes, one observation $$r_t \in \{0, 1\}$$ shifts $$\hat{\mu}_{t,a}$$ by at most $$\frac{1}{n_{t,a} + 1}$$. Whenever $$\lvert \hat{\mu}_{t,a} - \mu_{-a}^* \rvert > \frac{1}{n_{t,a} + 1}$$, a single outcome cannot push $$\hat{\mu}_{t+1,a}$$ across $$\mu_{-a}^*$$. As a result, $$I_V^{\text{1-step}} = 0$$ even when $$\mathrm{Beta}(\alpha_{t,a}, \beta_{t,a})$$ places substantial probability mass beyond $$\mu_{-a}^*$$ ([Ryzhov, Powell & Frazier, 2012](https://doi.org/10.1287/opre.1110.0999)).

   Arm $$a$$ can still overtake $$\mu_{-a}^*$$ over *multiple* pulls $$m \ge 1$$ with outcomes $$r_{t:t+m-1} = (r_t, \dots, r_{t+m-1})$$. Holding competing arms at $$\mu_{-a}^*$$, the $$m$$-sample EVSI for the $$\tau$$-step continuation decision is

   $$
   \begin{aligned}
   I_V^{m\text{-step}}(\theta_a;\, r_{t:t+m-1} \mid a) &\;:=\; J(b_t) \;-\; \mathbb{E}_{r_{t:t+m-1}}\!\big[J(b_{t+m})\big] \\
   &\;=\; \tau\,\lambda\,\Big(\mathbb{E}_{r_{t:t+m-1}}\!\big[\max(\mu_{-a}^*,\, \hat{\mu}_{t+m,a})\big] - \max(\mu_{-a}^*,\, \hat{\mu}_{t,a})\Big).
   \end{aligned}
   $$

   Because $$\mathbb{E}[\hat{\mu}_{t+m+1,a} \mid r_{t:t+m-1}] = \hat{\mu}_{t+m,a}$$ and $$u \mapsto \max(\mu_{-a}^*, u)$$ is convex, Jensen's inequality implies that $$0 \le I_V^{\text{1-step}} \le I_V^{m\text{-step}}$$ increases monotonically with $$m$$. For fixed $$\theta_a$$, $$\hat{\mu}_{t+m,a} \to \theta_a$$ as $$m \to \infty$$ by the strong law of large numbers. Therefore $$I_V^{m\text{-step}}$$ converges **exactly** to single-arm EVPI:

   $$
   \begin{aligned}
   \lim_{m \to \infty} I_V^{m\text{-step}} &\;=\; \tau\,\lambda\,\Big(\mathbb{E}_{\theta_a \sim b_t}\!\big[\max(\mu_{-a}^*,\, \theta_a)\big] - \max(\mu_{-a}^*,\, \hat{\mu}_{t,a})\Big) \\
   &\;=:\; \tau\,\lambda\,h_V(b_t;\, a).
   \end{aligned}
   $$

   Evaluating $$I_V^{m\text{-step}}$$ at finite $$m > 1$$ requires summing over $$m + 1$$ binomial outcomes. Its $$m \to \infty$$ limit $$h_V(b_t; a)$$ has an exact closed form in terms of the regularized incomplete beta function $$I_x(\alpha, \beta)$$:

   $$
   h_V(b_t;\, a) \;=\; \mu_{-a}^*\,I_{\mu_{-a}^*}(\alpha_{t,a},\, \beta_{t,a}) \;+\; \hat{\mu}_{t,a}\Big(1 - I_{\mu_{-a}^*}(\alpha_{t,a} + 1,\, \beta_{t,a})\Big) \;-\; \max\!\big(\mu_{-a}^*,\, \hat{\mu}_{t,a}\big).
   $$

   In practice, $$h_V(b_t; a)$$ is the **expected per-step drop in missed-reward probability if repeated sampling revealed $$\theta_a$$ completely**. For a challenger arm ($$\hat{\mu}_{t,a} \le \mu_{-a}^*$$), $$h_V(b_t; a) = \mathbb{E}[\max(0, \theta_a - \mu_{-a}^*)]$$ is the expected gain if $$\theta_a$$ exceeds the current leader $$\mu_{-a}^*$$. For the leading arm ($$\hat{\mu}_{t,a} > \mu_{-a}^*$$), $$h_V(b_t; a) = \mathbb{E}[\max(0, \mu_{-a}^* - \theta_a)]$$ is the expected loss avoided by switching to the runner-up $$\mu_{-a}^*$$ if the leader turns out worse. Both quantities decay to zero as $$n_{t,a} \to \infty$$.

4. **Crediting a single pull by linear interpolation.** We cannot subtract the full $$m \to \infty$$ value $$\tau\,\lambda\,h_V(b_t; a)$$ inside $$G_{\mathrm{CL}}(a)$$, because choosing $$a_t = a$$ pays for one pull and collects only one outcome $$r_t$$. After observing $$r_t \in \{0, 1\}$$, the Beta posterior mean updates with step size $$\eta_{t,a} = \frac{1}{n_{t,a} + 1}$$:

   $$
   \begin{aligned}
   \hat{\mu}_{t+1,a}(r_t) &\;=\; \frac{\alpha_{t,a} + r_t}{n_{t,a} + 1} \\
   &\;=\; (1 - \eta_{t,a})\,\hat{\mu}_{t,a} + \eta_{t,a}\,r_t, \qquad \eta_{t,a} \;:=\; \frac{1}{n_{t,a} + 1}.
   \end{aligned}
   $$

   Given $$\theta_a$$, one pull moves the posterior mean in expectation a fraction $$\eta_{t,a} = \frac{1}{n_{t,a} + 1}$$ of the distance from the current estimate $$\hat{\mu}_{t,a}$$ ($$m = 0$$) to $$\theta_a$$ ($$m \to \infty$$): $$\mathbb{E}[\hat{\mu}_{t+1,a} \mid \theta_a] = (1 - \eta_{t,a})\,\hat{\mu}_{t,a} + \eta_{t,a}\,\theta_a$$. Linearly interpolating $$f(u) = \max(\mu_{-a}^*, u)$$ between $$u = \hat{\mu}_{t,a}$$ and $$u = \theta_a$$ smooths across the kink at $$\mu_{-a}^*$$:

   $$
   f\!\big((1 - \eta_{t,a})\,\hat{\mu}_{t,a} + \eta_{t,a}\,\theta_a\big) \;\approx\; (1 - \eta_{t,a})\,f(\hat{\mu}_{t,a}) + \eta_{t,a}\,f(\theta_a).
   $$

   Taking the expectation over $$\theta_a \sim b_t$$ credits one pull with fraction $$\eta_{t,a} = \frac{1}{n_{t,a} + 1}$$ of the $$m \to \infty$$ value ([Ryzhov, Powell & Frazier, 2012](https://doi.org/10.1287/opre.1110.0999)):

   $$
   \begin{aligned}
   I_V(\theta_a;\, r_t \mid a) &\;\approx\; \eta_{t,a}\,\lim_{m \to \infty} I_V^{m\text{-step}}(\theta_a;\, r_{t:t+m-1} \mid a) \\
   &\;=\; \tau\,\lambda\,\frac{h_V(b_t;\, a)}{n_{t,a} + 1}.
   \end{aligned}
   $$

   Substituting $$G_{\mathrm{OL}}(a)$$ and $$I_V$$ into $$G_{\mathrm{CL}}(a) = G_{\mathrm{OL}}(a) - I_V$$ gives the closed-loop objective:

   $$
   \begin{aligned}
   G_{\mathrm{CL}}(a) &\;=\; (1 + \tau)\,V(1) \\
   &\quad\;+\; \lambda\,\Bigg[\,\underbrace{(1 - \hat{\mu}_{t,a}) + \tau\,(1 - \hat{\mu}^*_t)}_{\text{expected missed-reward cost}} \;-\; \underbrace{\tau\,\frac{h_V(b_t;\, a)}{n_{t,a} + 1}}_{\text{DeGroot EVSI}}\,\Bigg].
   \end{aligned}
   $$

   In one-step active inference $$G_1(a)$$, $$\lambda$$ multiplied only the missed-reward cost while Shannon information gain remained unscaled, so $$\lambda$$ had to be tuned by hand. In $$G_{\mathrm{CL}}(a)$$, **$$\lambda > 0$$ multiplies both the missed-reward cost and DeGroot EVSI**, so it cancels out under greedy selection:

   $$
   \begin{aligned}
   a_t &\;=\; \arg\min_{a} G_{\mathrm{CL}}(a) \\
   &\;=\; \arg\min_{a} \left[\,(1 - \hat{\mu}_{t,a}) \;-\; \tau\,\frac{h_V(b_t;\, a)}{n_{t,a} + 1}\,\right].
   \end{aligned}
   $$

5. **Setting the effective continuation horizon $$\tau = \tau_{\mathrm{eff}}(b_t)$$ in open-ended tasks.** Neither the total trial count nor the switching rate is passed to the decision rule. Suppose a controller fixes a constant lookahead $$\tau = M$$, or equivalently a constant discount factor $$\gamma_{\mathrm{disc}} < 1$$ with $$M = \frac{1}{1 - \gamma_{\mathrm{disc}}}$$. Such a controller ignores Noisy-TV distractors, **but still suffers from incomplete learning ($$p_{\text{stuck}}(M) > 0$$) on open-ended stationary bandits** ([Brezzi & Lai, 2002](https://doi.org/10.1016/S0165-1889(01)00028-8); [Ryzhov, Powell & Frazier, 2012](https://doi.org/10.1287/opre.1110.0999)). Comparing $$G_{\mathrm{CL}}(a)$$ with $$G_1(a)$$ shows that $$1/\lambda$$ in active inference played the role of a fixed horizon $$M$$.

   The current belief $$b_t$$ already tracks the effective age of the active reward contingency through the **total sample count** accumulated above the uniform $$\mathrm{Beta}(1, 1)$$ prior. We therefore set $$\tau$$ equal to this belief count:

   $$
   \tau_{\mathrm{eff}}(b_t) \;:=\; 1 \;+\; \sum_{j=1}^{K} \big(\alpha_{t,j} + \beta_{t,j} - 2\big).
   $$

   This rule adapts to both stationary and changing tasks without an external clock $$t$$ or an oracle hazard rate:
   - **Stationary conjugate updates.** Without forgetting, each trial adds one observation count, so $$\tau_{\mathrm{eff}}(b_t) = t + 1$$. This scaling matches the open-ended horizon growth of [Lai (1987)](https://doi.org/10.1214/aos/1176350495) and mirrors Bayes-UCB's $$1 - 1/(t + 1)$$ quantile.
   - **Volatility-modulated belief updates.** Under the variational SMiLe rule ([Marković & Kiebel, 2016](https://doi.org/10.3389/fncom.2016.00033); [Liakoni et al., 2021](https://doi.org/10.1162/neco_a_01352)) or hierarchical volatility filters ([Marković, Goschke & Kiebel, 2020](https://doi.org/10.3758/s13415-020-00837-x); [Piray & Daw, 2020](https://doi.org/10.1371/journal.pcbi.1007963)), unexpected outcomes discount $$(\alpha_{t,j}, \beta_{t,j})$$ back toward $$(1, 1)$$. During stable blocks, $$\tau_{\mathrm{eff}}(b_t)$$ settles near the expected block length $$1/\rho$$. After an unexpected switch, $$\tau_{\mathrm{eff}}(b_t)$$ drops automatically. Volatility estimation stays inside belief updating, while $$G_{\mathrm{CL}}(a)$$ remains a parameter-free function of $$b_t$$.

Minimizing $$G_{\mathrm{CL}}(a)$$ with $$\tau_{\mathrm{eff}}(b_t)$$ resolves both failure modes of $$G_1(a)$$:

- **Complete learning with Lai–Robbins $$\frac{\ln t}{2\Delta^2}$$ scaling.** In stationary tasks ($$\tau_{\mathrm{eff}}(b_t) = t + 1$$), any finitely sampled arm retains $$h_V(b_t; a) > 0$$ while $$\tau_{\mathrm{eff}}(b_t)$$ grows with $$t$$. An unlucky optimal arm $$a^*$$ is always revisited, giving $$p_{\text{stuck}} = 0$$. Once a suboptimal arm falls below $$\mu_{-a}^*$$ by gap $$\Delta = \mu_{-a}^* - \hat{\mu}_{t,a} > 0$$, its upper Beta tail decays as $$h_V(b_t; a) \asymp \exp(-2 n_{t,a}\Delta^2)$$. Sampling stops when $$t \exp(-2 n_{t,a}\Delta^2) \approx \Delta$$, which yields $$n_{t,a} \approx \frac{\ln t}{2\Delta^2}$$.
- **Invariance to Noisy-TV distractors.** Display symbols $$c_t$$ carry no information about $$\theta_a$$ and contribute zero to $$h_V(b_t; a)$$ at every horizon $$\tau_{\mathrm{eff}}(b_t)$$.

## Empirical Benchmark Across Three Open-Ended Bandit Regimes

To test these predictions, we ran a paired Monte Carlo benchmark ([`run_bandits_blog.py`](https://github.com/dimarkov/bethe-mpc/blob/main/experiments/run_bandits_blog.py) in [`bethe-mpc`](https://github.com/dimarkov/bethe-mpc), $$N = 400$$ random seeds). None of the controllers receives the total trial count. Following our 2021 benchmark setup, we compare greedy one-step Shannon EFE, Bayes-UCB, Optimistic Thompson Sampling, and open-ended DeGroot MPC across three tasks:

- **Regime A (Stationary 10-Arm Bandit, $$10^6$$ trials).** One optimal arm pays reward with probability $$0.60$$ and nine suboptimal arms pay $$0.50$$ ($$\Delta = 0.10$$). All controllers share exact conjugate Beta updates, and Shannon EFE uses our 2021 stationary setting $$\lambda = 0.20$$.
- **Regime B (Stationary 10-Arm + Noisy-TV Arm, $$500$$ trials).** We add an 11th zero-reward arm ($$\theta_{11} = 0$$) to the 10-arm bandit of Regime A. Each pull of arm 11 flashes one of $$M = 100$$ uniform random display symbols tracked by a flat prior $$\boldsymbol{\phi}_{11} \sim \mathrm{Dir}(1, \dots, 1)$$.
- **Regime C (Dynamic Switching 10-Arm Bandit with Shared SMiLe, $$10{,}000$$ trials).** One active best arm pays $$0.70$$ and nine arms pay $$0.50$$ ($$\Delta = 0.20$$). At each trial, the best arm switches randomly to another arm with hazard probability $$\rho = 0.02$$ (mean block length 50 trials). All controllers share the exact variational SMiLe belief update from our 2021 study. For Shannon EFE, we evaluate both the stationary weight $$\lambda = 0.20$$ and the five-fold higher weight $$\lambda = 1.00$$ used in our 2021 switching experiments.

<figure class="blog-fig">
  <img src="/img/blog/actinf-mpc/fig1_2_bandit_regret_benchmarks.svg" alt="Three-panel open-ended 10-arm bandit benchmark over 400 paired seeds (shaded 95% CI): (A) Stationary 10-arm bandit up to 10^6 trials on a log axis where Shannon EFE (lambda=0.20) leads at 10^3 (45.4) before diverging linearly to 10,556 (10.5% stuck), while parameter-free DeGroot MPC stays lowest at 218.8 below Optimistic TS (334.6) and Bayes-UCB (456.5). (B) Stationary 10-arm bandit plus zero-reward M=100-symbol Noisy-TV arm over 500 trials where Shannon EFE spends 56.4% of pulls on the distractor (186.1 regret) while DeGroot MPC stays at 35.1 (0.6% TV pulls). (C) Dynamic switching 10-arm bandit over 10,000 trials with shared SMiLe where parameter-free DeGroot MPC reaches 0.1500 regret rate, outperforming fixed-lambda Shannon EFE (0.1655), Bayes-UCB (0.1637), and Optimistic TS (0.1653), while retuning Shannon EFE five-fold to lambda=1.00 reaches 0.1360.">
  <figcaption><strong>Figure 2 · Regret across open-ended stationary, distractor, and dynamic switching 10-arm bandits (400 seeds, shaded 95% CI).</strong> <strong>(A)</strong> On the stationary 10-arm bandit (\(\theta^* = 0.60\) vs. nine \(0.50\) arms), greedy Shannon EFE (\(\lambda = 0.20\)) leads at \(t = 10^3\) (\(R = 45.4\)) but gets permanently stuck on \(10.5\%\) of runs, climbing to \(10{,}556\) cumulative regret by \(t = 10^6\). Parameter-free DeGroot MPC (\(218.8\), \(0.0\%\) stuck) maintains logarithmic \(\ln t\) scaling below Optimistic Thompson Sampling (\(334.6\)) and Bayes-UCB (\(456.5\)). <strong>(B)</strong> Adding an 11th zero-reward arm that flashes \(M = 100\) random display symbols diverts Shannon EFE onto the distractor for <strong>56.4% of the 500 trials</strong> (\(186.1\) regret). DeGroot MPC pulls the distractor on only <strong>0.6% of trials</strong> (\(35.1\) regret). <strong>(C)</strong> Under abrupt reward switches (\(\rho = 0.02\)) with shared SMiLe updates across all methods, parameter-free DeGroot MPC (\(0.1500\) regret rate) outperforms fixed-\(\lambda\) Shannon EFE (\(\lambda = 0.20\), \(0.1655\)), Bayes-UCB (\(0.1637\)), and Optimistic TS (\(0.1653\)). Retuning Shannon EFE five-fold to \(\lambda = 1.00\) lowers the switching regret rate to \(0.1360\), at the cost of much higher incomplete learning in stationary tasks.</figcaption>
</figure>

<div class="table-wrap">
<table>
  <thead>
    <tr>
      <th>Controller (Open-Ended)</th>
      <th>Stationary \(R_{10^3}\) / \(R_{10^6}\) (Stuck %)</th>
      <th>+ Noisy-TV \(R_{500}\) (TV Pull %)</th>
      <th>Switching \(R_t / t\) at \(10^4\)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><strong>ActInf · Greedy Shannon EFE (\(\lambda = 0.20\))</strong></td>
      <td>\(45.4\) / <strong>\(10{,}556 \pm 3{,}006\) (10.5%)</strong></td>
      <td><strong>\(186.1 \pm 1.1\) (56.4%)</strong></td>
      <td>\(0.1655 \pm 0.0001\) <em>(\(0.1360\) at \(\lambda = 1.0\))</em></td>
    </tr>
    <tr>
      <td><strong>Bayesian UCB</strong></td>
      <td>\(65.7\) / \(456.5 \pm 6.2\) (0.0%)</td>
      <td>\(40.3 \pm 0.7\) (0.9%)</td>
      <td>\(0.1637 \pm 0.0002\)</td>
    </tr>
    <tr>
      <td><strong>Optimistic Thompson Sampling</strong></td>
      <td>\(61.7\) / \(334.6 \pm 5.5\) (0.0%)</td>
      <td>\(39.1 \pm 0.8\) (1.0%)</td>
      <td>\(0.1653 \pm 0.0002\)</td>
    </tr>
    <tr>
      <td><strong>Open-Ended DeGroot MPC (\(G_{\mathrm{CL}}\), parameter-free)</strong></td>
      <td>\(49.4\) / <strong>\(218.8 \pm 27.5\) (0.0%)</strong></td>
      <td><strong>\(35.1 \pm 1.2\) (0.6%)</strong></td>
      <td><strong>\(0.1500 \pm 0.0003\)</strong></td>
    </tr>
  </tbody>
</table>
</div>

## Revisiting Our 2021 Conclusions

Table 1 and Figure 2 clarify three aspects of our 2021 findings:

1. **Why active inference looked strong early on yet failed asymptotically in stationary bandits.** Fixed-$$\lambda$$ Shannon EFE behaves like a fixed-horizon Bayesian controller ($$M \sim 1/\lambda$$). At $$\lambda = 0.20$$, it achieves the lowest cumulative regret at $$t = 10^3$$ ($$45.4$$), outperforming both Bayes-UCB ($$65.7$$) and Optimistic Thompson Sampling ($$61.7$$). Over longer horizons, $$10.5\%$$ of runs lock permanently onto a suboptimal arm after early losses on $$a^*$$, driving ensemble regret past $$10{,}500$$ by $$t = 10^6$$ (Figure 2A). Scaling the value-weighted DeGroot term $$h_V(b_t; a)/(n_{t,a} + 1)$$ by the belief count $$\tau_{\mathrm{eff}}(b_t)$$ keeps the strong short-horizon performance ($$49.4$$ at $$10^3$$) while maintaining complete logarithmic learning out to $$10^6$$ ($$218.8$$, $$0.0\%$$ stuck).
2. **Why switching bandits favored a higher preference weight in 2021.** In a reward-only switching bandit (Figure 2C), surprise-modulated forgetting caps effective sample counts near $$1/\rho$$ and pulls unvisited arms back toward the prior so no arm freezes forever. Keeping the stationary weight $$\lambda = 0.20$$ explores too aggressively for 50-trial blocks and yields a $$0.1655$$ regret rate, slightly behind Bayes-UCB with SMiLe ($$0.1637$$). In our 2021 switching experiments, raising $$\lambda$$ five-fold to $$\lambda = 1.00$$ matched the shorter effective block horizon and reached $$0.1360$$. Without retuning any parameter between stationary and volatile tasks, $$\tau_{\mathrm{eff}}(b_t)$$ in $$G_{\mathrm{CL}}(a)$$ adapts automatically from the SMiLe belief counts and reaches $$0.1500$$.
3. **Where value-weighted EVSI diverges from Shannon novelty.** Beyond reward-only bandits, actions typically generate multi-category sensory observations alongside sparse rewards. Unweighted Shannon novelty spends $$56.4\%$$ of the 500 trials (~282 pulls) learning the 100-symbol histogram of the zero-reward arm (Figure 2B). DeGroot EVSI assigns zero exploration value to reward-irrelevant observations ($$0.6\%$$ pulls) while using the same parameter-free rule across all three regimes.

{% assign p2 = site.posts | where: "url", "/blog/active-inference-mpc-part-2-habits/" | first %}
In {% if p2 %}**[Part 2]({{ p2.url }})**{% else %}**Part 2** *(forthcoming)*{% endif %}, we move from parameter exploration in single-step bandits to multi-step sequential control. There we examine how closed-loop KL control reshapes our Bayesian models of **habit learning and goal-directed arbitration** ([Schwöbel, Marković, Smolka & Kiebel, 2021](https://doi.org/10.1016/j.jmp.2020.102472), [2024](https://doi.org/10.1371/journal.pcbi.1012228)).

## References

- Brezzi, M., & Lai, T. L. (2002). [Optimal learning and experimentation in bandit problems](https://doi.org/10.1016/S0165-1889(01)00028-8). *Journal of Economic Dynamics and Control*, 27(1), 87–108.
- DeGroot, M. H. (1962). [Uncertainty, information, and sequential experiments](https://doi.org/10.1214/aoms/1177704567). *Annals of Mathematical Statistics*, 33(2), 404–419.
- Frazier, P. I., Powell, W. B., & Dayanik, S. (2008). [A knowledge-gradient policy for sequential information collection](https://doi.org/10.1137/070693424). *SIAM Journal on Control and Optimization*, 47(5), 2410–2439.
- Friston, K., FitzGerald, T., Rigoli, F., Schwartenbeck, P., O'Doherty, J., & Pezzulo, G. (2016). [Active inference and learning](https://doi.org/10.1016/j.neubiorev.2016.06.022). *Neuroscience & Biobehavioral Reviews*, 68, 862–879.
- Howard, R. A. (1966). [Information value theory](https://doi.org/10.1109/tssc.1966.300074). *IEEE Transactions on Systems Science and Cybernetics*, 2(1), 22–26.
- Kaufmann, E., Cappé, O., & Garivier, A. (2012). [On Bayesian upper confidence bounds for bandit problems](https://proceedings.mlr.press/v22/kaufmann12.html). *AISTATS (PMLR 22)*, 592–600.
- Kaufmann, R. (2026). [*Active Inference is Optimal Control*](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7504418). SSRN 7504418.
- Lai, T. L. (1987). [Adaptive treatment allocation and the multi-armed bandit problem](https://doi.org/10.1214/aos/1176350495). *Annals of Statistics*, 15(3), 1091–1114.
- Lai, T. L., & Robbins, H. (1985). [Asymptotically efficient adaptive allocation rules](https://doi.org/10.1016/0196-8858(85)90002-8). *Advances in Applied Mathematics*, 6(1), 4–22.
- Liakoni, V., Modirshanechi, A., Gerstner, W., & Brea, J. (2021). [Learning in volatile environments with the Bayes factor surprise](https://doi.org/10.1162/neco_a_01352). *Neural Computation*, 33(2), 269–340.
- Marković, D., Goschke, T., & Kiebel, S. J. (2020). [Meta-control of the exploration-exploitation dilemma emerges from probabilistic inference over a hierarchy of time scales](https://doi.org/10.3758/s13415-020-00837-x). *Cognitive, Affective, & Behavioral Neuroscience*, 21(3), 509–533.
- Marković, D., & Kiebel, S. J. (2016). [Comparative analysis of behavioral models for adaptive learning in changing environments](https://doi.org/10.3389/fncom.2016.00033). *Frontiers in Computational Neuroscience*, 10, 33.
- Marković, D., Stojić, H., Schwöbel, S., & Kiebel, S. J. (2021). [An empirical evaluation of active inference in multi-armed bandits](https://doi.org/10.1016/j.neunet.2021.08.018). *Neural Networks*, 144, 229–246 ([arXiv:2101.08699](https://arxiv.org/abs/2101.08699)).
- Piray, P., & Daw, N. D. (2020). [A simple model for learning in volatile environments](https://doi.org/10.1371/journal.pcbi.1007963). *PLOS Computational Biology*, 16(7), e1007963.
- Rothschild, M. (1974). [A two-armed bandit theory of market pricing](https://doi.org/10.1016/0022-0531(74)90066-0). *Journal of Economic Theory*, 9(2), 185–202.
- Ryzhov, I. O., Powell, W. B., & Frazier, P. I. (2012). [The knowledge gradient algorithm for a general class of online learning problems](https://doi.org/10.1287/opre.1110.0999). *Operations Research*, 60(1), 180–195.
- Schwöbel, S., Marković, D., Smolka, M. N., & Kiebel, S. J. (2021). [Balancing control: A Bayesian interpretation of habitual and goal-directed behavior](https://doi.org/10.1016/j.jmp.2020.102472). *Journal of Mathematical Psychology*, 100, 102472.
- Schwöbel, S., Marković, D., Smolka, M. N., & Kiebel, S. J. (2024). [Joint modeling of choices and reaction times based on Bayesian contextual behavioral control](https://doi.org/10.1371/journal.pcbi.1012228). *PLOS Computational Biology*, 20(7), e1012228.
