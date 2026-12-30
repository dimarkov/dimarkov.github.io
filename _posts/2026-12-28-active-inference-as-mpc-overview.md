---
layout: post
title: "From Bethe Active Inference to Model Predictive Control: An Overview"
short_title: "Overview · From Bethe Active Inference to MPC"
series: "actinf-mpc"
series_order: 0
series_label: "Series Overview · Part 0 of 3"
date: 2026-12-28
math: true
tags: ["active inference", "optimal control", "MPC", "Bethe free energy"]
summary: "We revisit our 2018 Bethe active inference paper through Rafael Kaufmann's 'Active Inference is Optimal Control' (2026). Switching from open-loop sum-product inference to closed-loop belief-space MPC resolves our 2018 grid-world puzzle and motivates a fresh look at our work on bandits, habits, and message passing."
description: "Revisiting Schwöbel, Kiebel & Marković (2018) through belief-space Model Predictive Control and Rafael Kaufmann's Active Inference is Optimal Control (2026)."
---

Eight years ago, Sarah Schwöbel, Stefan Kiebel, and I published [*Active Inference, Belief Propagation, and the Bethe Approximation*](https://doi.org/10.1162/neco_a_01108) (*Neural Computation*, 2018). Consider an agent planning over a horizon of $$T$$ steps in a partially observable environment. At each step $$k$$, the world occupies a **hidden (latent) state** $$s_k \in S$$, emits a noisy **observation** $$o_k \in O$$, and transitions to $$s_{k+1}$$ under the agent's **action** $$a_k \in A$$ with generative dynamics $$P(s_{k+1} \mid s_k, a_k)\,P(o_{k+1} \mid s_{k+1})$$. At the time, discrete active inference evaluated candidate **open-loop action sequences** $$\pi = (a_1, \dots, a_{T-1}) \in A^{T-1}$$ under a mean-field variational approximation that factored state beliefs independently across time steps: $$q(s_{1:T}\mid \pi) = \prod_{k=1}^T q(s_k \mid \pi)$$. Severing temporal links between $$s_{k-1}$$ and $$s_k$$ broke sequential planning in noisy environments. Under gradient descent on the mean-field free energy, forward predictions from past observations collided with backward pulls from goal preferences and collapsed multimodal trajectory beliefs onto physically impossible state transitions. Agents effectively planned impossible jumps across a grid world.

To fix this trajectory defect, we made two departures from the standard active inference recipe of the mid-2010s:

1. **Pairwise Bethe factorization.** We replaced independent time-slice marginals with the Bethe pairwise Markov-chain factorization $$q(s_{1:T} \mid \pi) = q(s_1 \mid \pi)\prod_{k=2}^T \frac{q(s_k, s_{k-1} \mid \pi)}{q(s_{k-1} \mid \pi)}$$. This turned variational minimization along the state chain into exact forward–backward belief propagation.
2. **A single joint variational free energy instead of separate Expected Free Energy.** We did not construct a separate policy score $$\ln p(\pi) = -G_{\text{expected}}(\pi)$$ with ambiguity or information-gain bonuses. Instead, we encoded goals through a target preference distribution $$\bar{p}$$ with **goal cost** $$V = -\ln \bar{p}$$, tilting the generative model into a target trajectory distribution $$P_V \propto e^{-V} P$$. Policy beliefs $$q(\pi)$$ then followed directly from minimizing the joint relative entropy $$F[q] = D_{\mathrm{KL}}(q \parallel P_V)$$ across past observed and future unobserved steps.

The Bethe formulation solved the trajectory problem completely. Impossible state jumps vanished, multimodality survived belief updates, and goal-reaching accuracy under observation noise rose from below 60% to over 95%. Yet it left us with an open question that we flagged in the Discussion and Appendix of our 2018 paper. Under our predicted free energy, **agents did not appear to seek out informative states**. On a $$4 \times 4$$ grid whose observation noise dropped from west to east, the Bethe agent showed no intrinsic preference for routing through the noiseless eastern column to localize itself. We concluded at the time that deriving policy selection directly from variational free energy stripped away the epistemic (uncertainty-reducing) drive of Expected Free Energy (EFE).

Over the following years, that open question pulled our group in two directions. Sarah stuck deliberately with the pure Bethe agent across all of her subsequent work. That body of work covered habitual and goal-directed control ([Schwöbel, Marković, Smolka & Kiebel, 2021](https://doi.org/10.1016/j.jmp.2020.102472)), joint choice and reaction-time modeling ([Schwöbel, Marković, Smolka & Kiebel, 2024](https://doi.org/10.1371/journal.pcbi.1012228)), nonparametric contextual structure learning ([Hranova, Kiebel, Smolka & Schwöbel, 2026](https://doi.org/10.1371/journal.pcbi.1015016)), and external collaborations on cognitive effort and meta-control in conflict tasks ([Mittenbühler, Schwöbel, Dignath, Kiebel & Butz, 2024](https://escholarship.org/uc/item/5qs4b625)). In my reading, she saw the Bethe variational objective as a more principled description of planning as inference even without an epistemic foraging term. Her models replicated a wide range of biological behaviors, including outcome devaluation, task switching, and flanker and Stroop effects. Meanwhile, in our papers on neuronal message passing ([Parr, Marković, Kiebel & Friston, 2019](https://doi.org/10.1038/s41598-018-38246-3)) and multi-armed bandits ([Marković, Stojić, Schwöbel & Kiebel, 2021](https://doi.org/10.1016/j.neunet.2021.08.018)), we brought back explicit EFE epistemic bonuses whenever exploration mattered. Even then, my intuition was that discrete active inference remained misspecified because of its **open-loop** formulation. Searching for information naturally makes subsequent planning conditional on what that search turns up. When planning, we do not internally enumerate open-ended sequences of future actions and weigh those whole sequences against one another. Suppose you walk into another room to look for a red ball. You plan the search first. Only after locating the ball do you plan your next move based on where it lies. Expanding every possible future action sequence upfront is implausible. At that time, I was not familiar with **Model Predictive Control (MPC)** or **[DeGroot's (1962)](https://doi.org/10.1214/aoms/1177704567) Expected Value of Sample Information (EVSI)**, so I lacked a principled mathematical framework to turn that intuition into a better formulation.

For the past decade, a widespread view in the active inference literature placed active inference *above* classical optimal control. Under that view, Kullback–Leibler (KL) control and reward maximization were purely exploitative special cases obtained by stripping Expected Free Energy of its epistemic bonuses. Rafael Kaufmann's recent paper [*Active Inference is Optimal Control*](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7504418) (SSRN 7504418, 2026) supplies the missing bridge and turns that hierarchy upside down. Evaluated over closed-loop feedback policies, stochastic optimal control already generates directed epistemic exploration without any added curiosity term. Looking back at our 2018 equations through **closed-loop MPC** confirms both Sarah's conviction that the variational objective needed no separate epistemic bonus and my intuition that open-loop sequence evaluation was the real bottleneck.

**Figure 1** contrasts the three planning architectures across the same two-action window ($$k = 1, 2, 3$$):

- **Open-loop active inference (Figure 1A–B)** commits upfront to a fixed action script $$\pi = (a_1, a_2)$$ before receiving the intermediate observation $$o_2$$. Replacing mean-field independence **(A)** with our 2018 Bethe chain **(B)** restores valid state transitions $$s_1 \to s_2 \to s_3$$ and minimizes $$D_{\mathrm{KL}}(q \parallel P_V)$$. However, $$q$$ still tilts future transitions optimistically (scoring each script by $$-\ln \mathbb{E}[e^{-V}]$$) and $$a_2$$ cannot react to $$o_2$$, so gathering information at step 1 has zero payoff.
- **Closed-loop Bethe MPC (Figure 1C)** summarizes past observations into the current **belief state** $$b_1(s_1) = P(s_1 \mid o_1)$$ via a forward Bayesian filter, clamps future dynamics $$P(s' \mid s, a)\,P(o' \mid s')$$ to the true generative model, and plans over **feedback policies** $$\pi_k(a_k \mid b_k)$$. Taking an informative action $$a_1$$ (*"search"*) branches over the possible next observations, such as $$o_2^{(1)}$$ (ball on the left) versus $$o_2^{(2)}$$ (ball on the right). Those observations update $$b_1$$ into sharp posterior beliefs $$b_2^{(1)}$$ and $$b_2^{(2)}$$, allowing the next action to adapt conditionally ($$a_2^{(1)}$$ versus $$a_2^{(2)}$$). Downstream steps beyond the lookahead window are summarized at each leaf by the **remaining cost-to-go** $$J(b_2)$$. Here $$J(b_2)$$ is the expected future cost from belief $$b_2$$ onward under optimal continuation, which avoids expanding the full tree to the horizon. Resolved beliefs $$b_2^{(1)}, b_2^{(2)}$$ allow accurate downstream choices and incur a strictly lower expected cost-to-go $$J(b_2)$$ than the unresolved belief $$b_2$$ left by an uninformative action $$a_1'$$ (*"guess"*). That drop in continuation cost $$J(b_2)$$ drives epistemic exploration automatically, with zero curiosity bonus in the objective.

<figure class="blog-fig">
  <img src="/img/blog/actinf-mpc/fig0_1_paradigm_evolution.svg" alt="Three-panel schematic using unified POMDP symbols (s_k, o_k, a_k, b_k, J) comparing Open-Loop Mean-Field Active Inference, 2018 Open-Loop Bethe Active Inference, and Closed-Loop Bethe MPC.">
  <figcaption><strong>Figure 1 · Evolution from open-loop variational chains to closed-loop Bethe MPC.</strong> <strong>(A)</strong> Open-loop mean-field active inference pre-commits to a fixed action sequence \(\pi = (a_1, a_2)\) and severs pairwise transitions \(s_{k-1} \to s_k\), causing multimodal collapse onto impossible state jumps and relying on separate EFE bonuses. <strong>(B)</strong> Our 2018 open-loop Bethe formulation restores exact pairwise dynamics along the Markov chain and optimizes \(D_{\mathrm{KL}}(q \parallel P_V)\), but lets future trajectory beliefs \(q\) tilt optimistically (\(-\ln \mathbb{E}[e^{-V}]\)) while keeping \(\pi = (a_1, a_2)\) unresponsive to intermediate observation \(o_2\). <strong>(C)</strong> Closed-loop Bethe MPC starts from filtered belief \(b_1\), clamps true transition and observation dynamics, and branches over possible observations \(o_2^{(1)}, o_2^{(2)}\) so the next action \(a_2^{(1)}, a_2^{(2)}\) adapts to the updated belief \(b_2^{(1)}, b_2^{(2)}\) before evaluating the remaining cost-to-go \(J(b_2)\). Directed exploration emerges automatically whenever resolved beliefs lower downstream cost.</figcaption>
</figure>

## What Kaufmann (2026) Establishes

Where did the belief that optimal control lacks directed exploration come from? On fully observable Markov decision processes (MDPs), dropping ambiguity and information-gain terms reduces discrete EFE to reward maximization or KL control ([Kappen, Gómez & Opper, 2012](https://doi.org/10.1007/s10994-012-5278-7); [Todorov, 2009](https://doi.org/10.1073/pnas.0710743106)). Prior comparisons ([Millidge et al., 2020](https://doi.org/10.1007/978-3-030-64919-7_1); [Da Costa et al., 2023](https://doi.org/10.1162/neco_a_01574)) therefore concluded that control objectives must be augmented with explicit epistemic bonuses to forage for information.

Kaufmann proves the converse. On continuous path space over a Markov-blanket diffusion (also in discrete time via Euler–Maruyama time-slicing), large-deviation conditioning on a target distribution (Sanov's theorem and Schrödinger bridges) and Shore–Johnson coherence axioms select a **unique canonical definition** of Expected Free Energy. That canonical objective is the **path-space relative entropy** between the controlled joint trajectory measure $$Q$$ and the preference-tilted passive reference measure $$P_V \propto e^{-V(s_T)} P_0$$:

$$
\begin{aligned}
G_{\mathrm{ctrl}}(\pi) &\;:=\; D_{\mathrm{KL}}\!\big(Q(s_{0:T}, o_{1:T} \mid \pi) \,\big\|\, P_V(s_{0:T}, o_{1:T})\big) \\
&\;=\; \mathbb{E}_{Q(\cdot\mid\pi)}\!\left[\sum_{t=0}^{T-1} c(a_t) + V(s_T)\right] + \text{const}.
\end{aligned}
$$

Here $$c(a_t) = D_{\mathrm{KL}}(Q(s_{t+1}\mid s_t, a_t)\,\|\,P_0(s_{t+1}\mid s_t))$$ measures physical actuation cost against passive dynamics $$P_0$$. Goal preferences $$V(s_T) = -\ln p(s_T)$$ are defined on external physical states rather than raw sensor readings, preventing <span class="term-tip" tabindex="0" data-tip="Wireheading (Ring & Orseau, 2011; Everitt & Hutter, 2016): manipulating an agent's reward or sensory input channel directly—what Kaufmann calls 'transducer wireheading' (tampering with the sensor rather than changing the external state of the world)—to register preferred outcomes without achieving the physical goal.">wireheading</span>. Unactuated observation likelihoods $$\ln \frac{P_0(o_{t+1}\mid s_{t+1})}{P_0(o_{t+1}\mid s_{t+1})} = 0$$ **cancel identically** inside the joint KL divergence. Adding an online deliberation penalty $$\frac{1}{\beta} \sum_t D_{\mathrm{KL}}(\pi_t(a_t \mid b_t) \,\|\, q_0(a_t))$$ against a habitual action prior $$q_0$$ turns canonical EFE minimization **over closed-loop feedback policies** $$\pi_t : \Delta(S) \to \Delta(A)$$ into finite-horizon **belief-space KL control**.

Crucially, **directed epistemic exploration requires zero curiosity bonus in the objective**:

- **Why KL control previously looked blind to exploration:** Prior benchmarks ([Millidge et al., 2020](https://doi.org/10.1007/978-3-030-64919-7_1)) restricted KL control to **open-loop action sequences** $$\pi = (a_0, \dots, a_{T-1}) \in A^T$$. Let $$b_1(s_1) = Q(s_1 \mid b_0, a_0)$$ denote the predictive belief after candidate first action $$a_0$$ before observing $$o_1$$. Let $$V_{a'}(s_1)$$ be the state-conditional cost of downstream plan $$a'$$, and let $$J(b) := \min_{a'} \mathbb{E}_{s \sim b}[V_{a'}(s)]$$ be the optimal continuation cost-to-go from belief $$b$$. Committing to $$a'$$ *before* seeing $$o_1$$ defines the **open-loop pragmatic risk** of action $$a_0$$:

  $$
  \begin{aligned}
  G_{\mathrm{OL}}(a_0) &\;:=\; \min_{a'} G_{\mathrm{ctrl}}(a_0, a') \\
  &\;=\; c(a_0) + J(b_1).
  \end{aligned}
  $$

  Because downstream actions cannot react to $$o_1$$, visiting an informative cue incurs movement cost $$c(a_0)$$ while leaving $$J(b_1)$$ unchanged. The operational value of information in open loop is identically zero.
- **How closed-loop control explores (DeGroot EVSI):** Now evaluate the objective over closed-loop policy trees $$\Pi_{\mathrm{CL}}$$ where downstream plan $$a'(o_1)$$ adapts to the Bayesian posterior $$b_1(o_1) = Q(s_1 \mid b_0, a_0, o_1)$$. The **closed-loop score** $$G_{\mathrm{CL}}(a_0)$$ splits into open-loop pragmatic risk minus **DeGroot information gain**, which equals [Howard's (1966)](https://doi.org/10.1109/tssc.1966.300074) Expected Value of Sample Information (EVSI):

  $$
  \begin{aligned}
  G_{\mathrm{CL}}(a_0) &\;:=\; \min_{a'(\cdot)} G_{\mathrm{ctrl}}\big(a_0,\, a'(\cdot)\big) \\
  &\;=\; c(a_0) \;+\; \mathbb{E}_{o_1 \sim Q(\cdot \mid b_0, a_0)}\!\big[J(b_1(o_1))\big] \\
  &\;=\; \underbrace{G_{\mathrm{OL}}(a_0)}_{\text{open-loop risk}} \;-\; \underbrace{\Big(H_V[b_1] - \mathbb{E}_{o_1 \sim Q(\cdot \mid b_0, a_0)}\!\big[H_V[b_1(o_1)]\big]\Big)}_{I_V(s_1;\, o_1 \mid a_0)\;\ge\;0\;\text{ (DeGroot EVSI)}}.
  \end{aligned}
  $$

Here $$H_V[b] := J(b) - \mathbb{E}_{s \sim b}[\min_{a'} V_{a'}(s)] \ge 0$$ is **[DeGroot's (1962)](https://doi.org/10.1214/aoms/1177704567) value-weighted uncertainty**, measuring the extra continuation cost of acting under belief $$b$$ rather than knowing the hidden state. The oracle baseline $$\mathbb{E}_{o_1}\mathbb{E}_{b_1(o_1)}[\min_{a'} V_{a'}] = \mathbb{E}_{b_1}[\min_{a'} V_{a'}]$$ cancels identically between the two $$H_V$$ terms.

Contrast this with **standard discrete Expected Free Energy** ([Friston et al., 2015](https://doi.org/10.1080/17588928.2015.1020053), [2017](https://doi.org/10.1162/NECO_a_00912); [Da Costa et al., 2023](https://doi.org/10.1162/neco_a_01574)). Those formulations evaluate open-loop sequences and omit the observation likelihood $$Q(o_1 \mid s_1)$$ from the numerator of the joint KL divergence. To recover exploration, they add **goal-independent Shannon entropy terms** directly to the objective. Depending on which variant is used, this produces two classic behavioral failure modes:

1. **Unweighted Shannon information gain and the "Noisy-TV" trap.** Writing EFE as expected outcome cost minus **Shannon mutual information**, $$\mathbb{E}_{Q(o_1 \mid a_0)}[-\ln \bar{p}(o_1)] - I_{\mathrm{Shannon}}(s_1; o_1 \mid a_0)$$, rewards every bit of hidden-state uncertainty reduction equally, regardless of whether that state matters for the goal. Consider an adaptation of the ["Noisy-TV" thought experiment](https://arxiv.org/abs/1810.12894) from curiosity-driven reinforcement learning ([Burda et al., 2019](https://arxiv.org/abs/1810.12894)). A room contains a television whose button reveals which of 16 random programs (a hidden state $$s_{\mathrm{TV}}$$) is airing, while food sits down a hallway signaled by a binary cue. Inspecting the TV yields $$\ln 16 \approx 2.77$$ nats of Shannon information gain, four times the $$\ln 2 \approx 0.69$$ nats of the food cue. A Shannon-EFE agent therefore gets stuck watching a task-irrelevant screen. Under **DeGroot EVSI**, knowing the TV channel changes zero reward-relevant downstream actions, so $$H_V[s_{\mathrm{TV}}] = 0$$ and the closed-loop controller walks straight past the TV to the food cue.
2. **Sensory ambiguity penalties and noisy-goal avoidance ("<span class="term-tip" tabindex="0" data-tip="Scotophobia (Greek skotos 'darkness' + phobos 'fear'): fear of the dark—the flip side of the 'dark-room problem,' where an ambiguity-penalized agent treats dark or poorly lit states as intrinsically aversive even when it knows the reward is there.">scotophobia</span>").** Writing EFE instead as state-preference divergence plus **sensory ambiguity**, $$D_{\mathrm{KL}}(Q(s_1 \mid a_0) \parallel \bar{p}(s_1)) + \mathbb{E}_{Q(s_1 \mid a_0)}[H[P(o_1 \mid s_1)]]$$, penalizes visiting states whose sensor readings have high conditional entropy $$H[P(o_1 \mid s_1)]$$. Suppose food sits inside a dimly lit room with blurry observations (high $$H[P(o_1 \mid s_1)]$$) next to an empty, brightly lit room with noiseless observations ($$H[P(o_1 \mid s_1)] = 0$$). A large ambiguity weight drives the agent *out* of the dimly lit room even when it already knows for certain that the food is inside. In canonical KL control $$D_{\mathrm{KL}}(Q(s, o) \parallel P_V(s, o))$$, unactuated observation likelihoods cancel ($$\ln \frac{P_0(o \mid s)}{P_0(o \mid s)} = 0$$). Sensor noise matters *only* when it prevents resolving a decision-relevant belief, and never penalizes a known goal state simply because the lights are dim.

## Critical Reflection on Schwöbel, Kiebel & Marković (2018)

Written in this unified POMDP notation, Equation (2.11) of [our 2018 paper](https://doi.org/10.1162/neco_a_01108) reveals that we were on the right path. Unlike Friston et al. ([2015](https://doi.org/10.1080/17588928.2015.1020053), [2017](https://doi.org/10.1162/NECO_a_00912)), at planning step $$t$$ given observed history $$o_{1:t}$$, we **kept** the joint posterior over future observations and states $$q(s_{1:T}, o_{t+1:T} \mid \pi)$$ in the numerator of our variational functional:

$$
\begin{aligned}
F[q] &\;=\; \sum_{s_{1:T},\, o_{t+1:T},\, \pi} q(s_{1:T}, o_{t+1:T}, \pi)\,\ln \frac{q(s_{1:T}, o_{t+1:T}, \pi)}{P(s_{1:T}, o_{1:T} \mid \pi)\,p(\pi)\,\bar{p}(o_{t+1:T})} \\
&\;=\; D_{\mathrm{KL}}\!\big(q \,\big\|\, P_V\big) \;-\; \ln Z,
\end{aligned}
$$

where $$P_V \propto p(\pi)\,P(s_{1:T}, o_{1:T} \mid \pi)\,\bar{p}(o_{t+1:T})$$ and $$\ln Z$$ is the normalizing log-evidence of past observations $$o_{1:t}$$. **Our 2018 "observed plus predicted free energy" was already Kaufmann's canonical path-space relative entropy $$D_{\mathrm{KL}}(q \parallel P_V)$$.** Replanning after every observation made our Bethe agent a genuine receding-horizon Model Predictive Controller against a target path distribution.

Why did our 2018 Bethe agent fail to exhibit [Fel'dbaum's (1960)](https://www.mathnet.ru/eng/at12624) dual control effect on epistemic tasks like the T-maze? Two structural choices separated our 2018 variational problem from closed-loop optimal control:

1. **Unclamped future dynamics (optimism bias).** Following the pure "planning as inference" recipe ([Attias, 2003](https://proceedings.mlr.press/v4/attias03a.html); [Botvinick & Toussaint, 2012](https://doi.org/10.1016/j.tics.2012.08.006)), we allowed $$q(s_{t+1:T}, o_{t+1:T} \mid \pi)$$ to optimize freely over future transitions and observations instead of clamping them to the true environmental kernels $$P(s_{k+1}\mid s_k, a_k)\,P(o_{k+1}\mid s_{k+1})$$. At the Bethe minimum (Eq. 2.36 of our 2018 paper), each sequence $$\pi$$ is scored by a negative log-partition function over the current belief $$b_t$$:

   $$
   \begin{aligned}
   F_\pi^*(b_t) &\;=\; -\ln \sum_{s_t \in S} b_t(s_t)\,z_\pi(s_t) \\
   &\;=\; -\ln \mathbb{E}_{P(\cdot \mid b_t, \pi)}\!\big[e^{-V}\big] \\
   &\;\le\; \mathbb{E}_{P(\cdot \mid b_t, \pi)}\big[V\big],
   \end{aligned}
   $$

   where $$z_\pi(s_t) := \mathbb{E}_{P(\cdot \mid s_t, \pi)}[e^{-V}]$$ is the backward sum-product desirability message from state $$s_t$$. As we noted in 2018, the resulting state beliefs *"do not correspond to optimal predictions, but are averaged over expected (preferred) future outcomes."* Economically, $$-\ln \mathbb{E}[e^{-V}]$$ is **exponentially risk-seeking**. Consider a two-step T-maze where one arm holds a goal reward of $$r = 1.5$$ nats (terminal cost $$-1.5$$), the other holds an equal penalty ($$+1.5$$), and each move costs $$c = 0.1$$ nats. Guessing an arm blindly has true expected cost $$+0.10$$ nats, which is worse than staying put at $$0.00$$. Under $$F_\pi^*$$, that same 50/50 gamble scores $$F_{\text{gamble}}^* = 0.1 - \ln \cosh(1.5) = -0.755$$ nats, making a blind gamble look better than staying put. Furthermore, $$F_\pi^*(b_t) = -\ln(b_t^\top z_\pi)$$ is **<span class="term-tip" tabindex="0" data-tip="Proof: z_π(s) > 0 does not depend on b_t, so u(b_t) = ∑_s b_t(s) z_π(s) is linear in b_t and ϕ(u) = −ln u is strictly convex (ϕ''(u) = 1/u² > 0; composition preserves convexity). Since Bayes posteriors average back to the prior (E_o[b_o] = b_t), Jensen's inequality gives E_o[F_π*(b_o)] ≥ F_π*(b_t).">convex</span>** in the belief $$b_t$$, so by Jensen's inequality future observations *increase* rather than decrease expected free energy. A controller can choose its actions $$\pi_t(a_t \mid b_t)$$, not the environment's stochastic outcomes. Clamping state transitions and observations to $$P$$ restores true expected cost.
2. **Open-loop policy strings instead of closed-loop policy trees.** Our 2018 policies $$\pi = (a_t, \dots, a_{T-1})$$ were fixed action strings. Step-by-step MPC replanning uses a new observation *once it arrives*, yet an open-loop planner **never plans to use a future observation**. On the T-maze, the open-loop sequence `(Cue, Left)` scores $$-0.655$$ nats under $$F_\pi^*$$ (or $$+0.20$$ nats under true expected cost), strictly worse than `(Left, Left)` by the extra $$0.10$$-nat step to the cue. In closed-loop control, downstream actions are chosen *after* updating to the posterior belief $$b_{t+1}(o_{t+1})$$. Reversing minimization and expectation via the Bellman recursion defines the belief-space cost-to-go:

   $$
   \begin{aligned}
   J_t(b_t) &\;=\; \min_{a_t \in A} \Big\{\, c(a_t) + \mathbb{E}_{P(o_{t+1} \mid b_t, a_t)}\!\Big[\, J_{t+1}\!\big(b_{t+1}(o_{t+1})\big) \,\Big] \Big\}, \\
   J_T(b_T) &\;=\; \mathbb{E}_{b_T}\big[V(s_T)\big].
   \end{aligned}
   $$

   This recursion makes $$J_t(b_t)$$ **<span class="term-tip" tabindex="0" data-tip="Proof: Every conditional action tree τ incurs a state-conditional cost α_τ(s), so its expected cost ∑_s b_t(s) α_τ(s) is linear in b_t. The pointwise minimum of linear functions, J_t(b_t) = min_τ ∑_s b_t(s) α_τ(s), is always concave: at b = λ b' + (1−λ) b'', its optimal tree τ* gives J_t(b) = λ(b'·α_τ*) + (1−λ)(b''·α_τ*) ≥ λ J_t(b') + (1−λ) J_t(b''). Hence Jensen's inequality reverses to E_o[J_{t+1}(b_o)] ≤ J_{t+1}(b_t), so observations lower expected cost.">concave</span>** in $$b_t$$ and recovers exact dual control.

### A Twist on Our 2018 Grid World

We implemented our 2018 Bethe architecture with clamped dynamics and closed-loop belief-space MPC in the companion JAX package [`bethe-mpc`](https://github.com/dimarkov/bethe-mpc). We then tested it on both the two-step T-maze ([`run_tmaze.py`](https://github.com/dimarkov/bethe-mpc/blob/main/experiments/run_tmaze.py)) and the $$4 \times 4$$ observation-uncertainty grid world ([`run_grid.py`](https://github.com/dimarkov/bethe-mpc/blob/main/experiments/run_grid.py)) from Figures 4 and 5a of [Schwöbel, Kiebel & Marković (2018)](https://doi.org/10.1162/neco_a_01108).

Recall the economics of the two-step T-maze with **goal reward $$r$$** and **per-step movement cost $$c$$**. Entering the rewarded arm yields terminal cost $$-r$$ nats, entering the wrong arm yields $$+r$$ nats, staying put costs $$0$$, and stepping to the cue or either arm costs $$c$$ nats:

- **Staying put** incurs zero movement cost and zero terminal reward ($$0$$ nats).
- **Guessing an arm blindly** pays $$c$$ to move and averages $$\tfrac{1}{2}(-r) + \tfrac{1}{2}(+r) = 0$$ terminal cost, losing $$+c$$ nats in expectation.
- **Detouring via the cue** pays **two moves** ($$c$$ at step 1 to read the cue plus $$c$$ at step 2 to enter the rewarded arm) and collects $$-r$$. Its net expected cost is $$2c - r$$ nats, which beats `Stay` if and only if **$$r > 2c$$**.

<figure class="blog-fig">
  <img src="/img/blog/actinf-mpc/fig0_2_grid_tmaze_contrast.svg" alt="Panels A and B compare 4,000 simulated trajectories on the 2018 4x4 noisy grid world between the 2018 open-loop Bethe averaged agent (63% East first, 97.2% goal reached) and exact closed-loop MPC (50/50 East/North tie, 100% goal reached). Panel C plots the T-maze cue-detour phase diagram across 1,681 pairs of goal reward r and step move cost c, showing a sharp transition along r = 2c.">
  <figcaption><strong>Figure 2 · Resolving the 2018 grid-world puzzle and the T-maze dual-control boundary.</strong> <strong>(A–B)</strong> Path flow across 4,000 episodes on the 2018 \(4 \times 4\) grid (start fixed at \((1,0)\), goal at \((3,2)\), uniform prior over the four south-west cells, with grey discs showing observation noise dropping from 50% in the west to 0% in the east column). Exact closed-loop MPC <strong>(B)</strong> splits its first move evenly between North and East and reaches the goal on 100% of episodes, showing that an early eastward detour has zero operational value of information. The 63% eastward bias of the open-loop Bethe averaged agent <strong>(A)</strong> comes solely from counting multiple shortest sequences from \((0,1)\) and \((1,1)\). <strong>(C)</strong> On the two-step T-maze across 1,681 pairs of goal reward \(r\) and per-step movement cost \(c\), the same closed-loop MPC objective detours to the cue whenever \(r > 2c\) and stays put when \(r < 2c\).</figcaption>
</figure>

The simulation delivers two lessons that reshape how we interpret our 2018 paper:

- **On the T-maze (Figure 2C), closed-loop MPC detours to the cue 100% of the time whenever $$r > 2c$$** (netting $$r - 2c = +1.30$$ nats when $$r = 1.5$$ and $$c = 0.1$$). When the cue is noisy (75% validity with a per-sample price), the controller automatically samples the cue repeatedly. It collects additional observations until the posterior belief strongly favors one arm or another observation costs more than it can save.
- **On our 2018 $$4 \times 4$$ grid (Figure 2A–B), the exact Bayes-optimal closed-loop controller *also* refuses to detour East early.** Across all 8 possible initial observations, the closed-loop optimal cost-to-go matches the full-information <span class="term-tip" tabindex="0" data-tip="QMDP (Littman, Cassandra &amp; Kaelbling, 1995): the 'Q-value of the underlying MDP' approximation, which averages each action's fully observable MDP Q-values across the current belief b_t. Because it assumes all remaining state uncertainty resolves after the next step, QMDP gives a full-information lower bound on the true POMDP cost-to-go.">QMDP</span> lower bound ([Littman, Cassandra &amp; Kaelbling, 1995](https://doi.org/10.1016/B978-1-55860-377-6.50052-9)) to within $$10^{-9}$$ nats, and going North ties going East identically. Why? Grid moves commute, so *every* shortest 4-step path to $$(3,2)$$ passes through the noiseless eastern column before the final row-dependent move. At step 4, the agent already knows whether to step `North` from $$(3,1)$$ or press `East` against the wall at $$(3,2)$$ to avoid overshooting. An open-loop sequence fixed at $$t = 0$$ loses $$0.79$$ nats from that step-4 ambiguity, **but receding-horizon replanning recovers all $$0.79$$ nats whether step 1 goes North or East**.

The absence of eastward "information foraging" that puzzled us in 2018 was **already the Bayes-optimal control law for that geometry**. An agent driven by an unweighted EFE ambiguity penalty to move East at step 1 is paying for early certainty that changes zero downstream decisions.

### Swapping Cue Noise and Reward Noise on the T-Maze

The two-step T-maze also exposes a counterintuitive asymmetry in standard discrete active inference ([Friston et al., 2015](https://doi.org/10.1080/17588928.2015.1020053), [2017](https://doi.org/10.1162/NECO_a_00912)). Compare two versions of the task parameterized by the same reliability $$p \in (1/2, 1)$$:

1. **Deterministic cue ($$p_{\text{cue}} = 1$$), stochastic reward ($$p_{\text{rew}} = p$$):** The cue reveals with certainty which arm is better, and that arm delivers the reward with probability $$p$$ (and the penalty with probability $$1 - p$$).
2. **Stochastic cue ($$p_{\text{cue}} = p$$), deterministic reward ($$p_{\text{rew}} = 1$$):** The cue indicates the truly rewarded arm with probability $$p$$, and that arm delivers the reward with certainty.

Over a two-step horizon ($$T = 2$$, one move to check the cue and one move to enter an arm), both tasks share **identical decision economics**. Visiting the cue and following its hint yields the winning outcome with probability $$p$$ and expected net cost $$2c - (2p - 1)r$$ in both cases. Yet standard open-loop Expected Free Energy produces qualitatively opposite behaviors across the swap. Because fixed action sequences cannot condition the second move on what the cue reveals, their expected pragmatic value from a 50/50 prior is zero in *both* tasks. As a result, the reward magnitude $$r$$ drops out of step-1 policy selection altogether, leaving only the difference in binary observation entropy $$H[\mathrm{Bern}(q)] = -q\ln q - (1-q)\ln(1-q)$$:

$$
G_{\mathrm{EFE}}(\text{Cue, Arm}) - G_{\mathrm{EFE}}(\text{Arm, Stay}) \;=\; c \;+\; H\!\big[\mathrm{Bern}(p_{\text{cue}})\big] \;-\; H\!\big[\mathrm{Bern}(p_{\text{rew}})\big].
$$

In **Case 1**, the deterministic cue has zero observation entropy while the stochastic arm has entropy $$H[\mathrm{Bern}(p)] > 0$$, so the EFE agent visits the cue even as $$r \to 0$$. In **Case 2**, entering an absorbing arm reveals deterministically whether the agent just won or lost ($$H = 0$$), which resolves uncertainty about the hidden context only *after* it is too late to switch arms, while the stochastic cue has entropy $$H[\mathrm{Bern}(p)] > 0$$. Because unweighted Shannon information gain does not distinguish actionable information gathered *before* committing from post-hoc certainty gained *by* committing, the open-loop EFE agent abandons the cue in Case 2 and guesses an arm directly for every $$r > 0$$.

Closed-loop belief-space MPC removes this paradox completely. For general cue reliability $$p_{\text{cue}}$$ and reward reliability $$p_{\text{rew}}$$, the closed-loop expected cost of visiting and following the cue is

$$
G_{\mathrm{CL}}(\text{Cue}) \;=\; 2c \;-\; \underbrace{(2p_{\text{cue}} - 1)(2p_{\text{rew}} - 1)\,r}_{\text{DeGroot EVSI } I_V},
$$

which is **symmetric under swapping $$p_{\text{cue}} \leftrightarrow p_{\text{rew}}$$**. At $$T = 2$$, Case 1 and Case 2 produce identical optimal action values $$Q^*$$ and identical finite-$$\beta$$ choice probabilities across every parameter setting. The two tasks differ only over longer horizons ($$T \ge 3$$) that permit sampling the cue *multiple* times, where repeated observations sharpen a noisy cue (Case 2) without changing an arm's payout coin flip (Case 1).

## Roadmap of the Three-Part Series

Viewing discrete active inference as closed-loop belief-space KL control motivates a second look at three lines of work we published between 2018 and 2024. Companion JAX simulations for all three parts are available in [`dimarkov/bethe-mpc`](https://github.com/dimarkov/bethe-mpc):

{% assign p1 = site.posts | where: "url", "/blog/active-inference-mpc-part-1-bandits/" | first %}
{% assign p2 = site.posts | where: "url", "/blog/active-inference-mpc-part-2-habits/" | first %}
{% assign p3 = site.posts | where: "url", "/blog/active-inference-mpc-part-3-message-passing/" | first %}

1. {% if p1 %}**[Part 1 · Rethinking Exploration in Multi-Armed Bandits]({{ p1.url }})**{% else %}**Part 1 · Rethinking Exploration in Multi-Armed Bandits** *(forthcoming)*{% endif %} revisits [Marković, Stojić, Schwöbel & Kiebel (*Neural Networks*, 2021)](https://doi.org/10.1016/j.neunet.2021.08.018), where myopic Expected Free Energy struggled on stationary bandits yet adapted quickly to switching bandits. We ask how replacing unweighted Shannon parameter novelty with value-weighted **DeGroot EVSI** is expected to change exploration across stationary, distractor, and non-stationary bandit tasks.
2. {% if p2 %}**[Part 2 · Habits as Action-Transition Priors in Closed-Loop Control]({{ p2.url }})**{% else %}**Part 2 · Habits as Action-Transition Priors in Closed-Loop Control** *(forthcoming)*{% endif %} revisits our Bayesian models of habitual and goal-directed control ([Schwöbel, Marković, Smolka & Kiebel, 2021](https://doi.org/10.1016/j.jmp.2020.102472), [2024](https://doi.org/10.1371/journal.pcbi.1012228)), which placed Dirichlet priors over open-loop action sequences of size $$\lvert A \rvert^T$$. We examine how reformulating habits as **step-wise action-transition priors** within closed-loop KL control avoids enumerating full sequences while letting automatic repetition compete directly with epistemic detours.
3. {% if p3 %}**[Part 3 · Neuronal Message Passing and Tractable Belief-Space MPC]({{ p3.url }})**{% else %}**Part 3 · Neuronal Message Passing and Tractable Belief-Space MPC** *(forthcoming)*{% endif %} revisits [Schwöbel, Kiebel & Marković (2018)](https://doi.org/10.1162/neco_a_01108) and [Parr, Marković, Kiebel & Friston (*Scientific Reports*, 2019)](https://doi.org/10.1038/s41598-018-38246-3), where perception and action selection shared a single sum-product factor graph. We investigate why single-chain sum-product message passing misses dual control under partial observability, and how coupling forward Bethe filtering with shallow belief branching over offline value approximations can keep closed-loop planning tractable over longer horizons.

## Appendix: Notation Cross-Reference to the Source Papers

This series uses a single self-contained POMDP notation throughout. For readers cross-checking equations directly against [Schwöbel, Kiebel & Marković (2018)](https://doi.org/10.1162/neco_a_01108), [*Sophisticated Inference* (2021)](https://doi.org/10.1162/neco_a_01351), or [Kaufmann (2026)](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7504418), the table below maps their symbols onto ours:

<div class="table-wrap">
<table>
  <thead>
    <tr>
      <th>Quantity</th>
      <th>This Series (POMDP)</th>
      <th><a href="https://doi.org/10.1162/neco_a_01108">Schwöbel, Kiebel &amp; Marković (2018)</a></th>
      <th><a href="https://doi.org/10.1162/neco_a_01351">Sophisticated Inference (2021)</a></th>
      <th><a href="https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7504418">Kaufmann (2026)</a></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>Hidden state</td>
      <td>\(s_t \in S\)</td>
      <td>\(h_t \in H\)</td>
      <td>\(s_\tau\)</td>
      <td>\(\eta_t \in \mathcal{X}_\eta\)</td>
    </tr>
    <tr>
      <td>Observation</td>
      <td>\(o_t \in O\)</td>
      <td>\(o_t\) (future \(\tilde{o}\))</td>
      <td>\(o_\tau\)</td>
      <td>\(s_t \in \mathcal{X}_s\)</td>
    </tr>
    <tr>
      <td>Action / policy</td>
      <td>\(a_t \in A\), feedback \(\pi_t(a_t \mid b_t)\)</td>
      <td>\(u_t\); open-loop \(\pi = u_{1:T-1}\)</td>
      <td>\(u_\tau\) (tree search)</td>
      <td>\(a_t\) (drift \(u_t\)), tree \(\pi \in \Pi_{\mathrm{CL}}\)</td>
    </tr>
    <tr>
      <td>Belief state</td>
      <td>\(b_t(s) = P(s_t \mid o_{\le t}, a_{<t})\)</td>
      <td>\(q(h_t \mid \pi)\)</td>
      <td>\(\mathbf{s}_\tau\)</td>
      <td>\(\hat{\mu}_t \in \Delta(\mathcal{X}_\eta)\)</td>
    </tr>
    <tr>
      <td>Target cost / preference</td>
      <td>\(V(s) = -\ln \bar{p}(s)\)</td>
      <td>\(\bar{p}(\tilde{o})\)</td>
      <td>\(C = -\ln P(s_\tau)\) or \(-\ln P(o_\tau)\)</td>
      <td>\(V(\eta) = -\ln p(\eta)\)</td>
    </tr>
    <tr>
      <td>Remaining cost-to-go</td>
      <td>\(J_t(b_t)\)</td>
      <td>Open-loop \(F_\pi^*(b_t)\)</td>
      <td>Recursive EFE \(G(u_\tau, \mathbf{s}_\tau)\)</td>
      <td>Soft value \(V_\beta(\hat{\mu}_t)\)</td>
    </tr>
    <tr>
      <td>Action prior / effort</td>
      <td>\(q_0(a)\), stage cost \(c(a)\)</td>
      <td>\(p(\pi)\)</td>
      <td>Habit prior \(E\)</td>
      <td>Passive \(P_0\), \(c(a)\), prior \(q_0(a)\)</td>
    </tr>
    <tr>
      <td>Deliberative precision</td>
      <td>\(\beta \in (0, \infty]\)</td>
      <td>Fixed (\(\beta = 1\))</td>
      <td>Fixed (\(\beta = 1\))</td>
      <td>\(\beta \in (0, \infty]\)</td>
    </tr>
  </tbody>
</table>
</div>

## References

- Attias, H. (2003). [Planning by probabilistic inference](https://proceedings.mlr.press/v4/attias03a.html). *AISTATS (PMLR R4)*, 9–16.
- Botvinick, M., & Toussaint, M. (2012). [Planning as inference](https://doi.org/10.1016/j.tics.2012.08.006). *Trends in Cognitive Sciences*, 16(10), 485–488.
- Burda, Y., Edwards, H., Storkey, A., & Klimov, O. (2019). [Exploration by random network distillation](https://arxiv.org/abs/1810.12894). *ICLR* ([arXiv:1810.12894](https://arxiv.org/abs/1810.12894)).
- Da Costa, L., Sajid, N., Parr, T., Friston, K., & Smith, R. (2023). [Reward maximization through discrete active inference](https://doi.org/10.1162/neco_a_01574). *Neural Computation*, 35(5), 807–852.
- DeGroot, M. H. (1962). [Uncertainty, information, and sequential experiments](https://doi.org/10.1214/aoms/1177704567). *Annals of Mathematical Statistics*, 33(2), 404–419.
- Fel'dbaum, A. A. (1960). [Dual control theory. I](https://www.mathnet.ru/eng/at12624). *Automation and Remote Control*, 21(9), 874–880.
- Friston, K., Rigoli, F., Ognibene, D., Mathys, C., Fitzgerald, T., & Pezzulo, G. (2015). [Active inference and epistemic value](https://doi.org/10.1080/17588928.2015.1020053). *Cognitive Neuroscience*, 6(4), 187–214.
- Friston, K., FitzGerald, T., Rigoli, F., Schwartenbeck, P., & Pezzulo, G. (2017). [Active inference: A process theory](https://doi.org/10.1162/NECO_a_00912). *Neural Computation*, 29(1), 1–49.
- Friston, K., Da Costa, L., Hafner, D., Hesp, C., & Parr, T. (2021). [Sophisticated inference](https://doi.org/10.1162/neco_a_01351). *Neural Computation*, 33(3), 713–763.
- Howard, R. A. (1966). [Information value theory](https://doi.org/10.1109/tssc.1966.300074). *IEEE Transactions on Systems Science and Cybernetics*, 2(1), 22–26.
- Hranova, S., Kiebel, S. J., Smolka, M. N., & Schwöbel, S. (2026). [Nonparametric Bayesian contextual control: Integrating automatisation and prior knowledge for stable adaptive behaviour](https://doi.org/10.1371/journal.pcbi.1015016). *PLOS Computational Biology*, 22(12), e1015016.
- Kappen, H. J., Gómez, V., & Opper, M. (2012). [Optimal control as a graphical model inference problem](https://doi.org/10.1007/s10994-012-5278-7). *Machine Learning*, 87(2), 159–182.
- Kaufmann, R. (2026). [*Active Inference is Optimal Control*](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7504418). SSRN 7504418 (Nov 25, 2026 revision).
- Littman, M. L., Cassandra, A. R., & Kaelbling, L. P. (1995). [Learning policies for partially observable environments: Scaling up](https://doi.org/10.1016/B978-1-55860-377-6.50052-9). *Machine Learning Proceedings 1995 (ICML)*, 362–370.
- Marković, D., Stojić, H., Schwöbel, S., & Kiebel, S. J. (2021). [An empirical evaluation of active inference in multi-armed bandits](https://doi.org/10.1016/j.neunet.2021.08.018). *Neural Networks*, 144, 229–246 ([arXiv:2101.08699](https://arxiv.org/abs/2101.08699)).
- Millidge, B., Tschantz, A., Seth, A. K., & Buckley, C. L. (2020). [On the relationship between active inference and control as inference](https://doi.org/10.1007/978-3-030-64919-7_1). *International Workshop on Active Inference*, Springer ([arXiv:2006.12964](https://arxiv.org/abs/2006.12964)).
- Mittenbühler, M., Schwöbel, S., Dignath, D., Kiebel, S. J., & Butz, M. V. (2024). [A rational trade-off between the costs and benefits of automatic and controlled processing](https://escholarship.org/uc/item/5qs4b625). *Proceedings of the Annual Meeting of the Cognitive Science Society*, 46, 473–480.
- Parr, T., Marković, D., Kiebel, S. J., & Friston, K. J. (2019). [Neuronal message passing using mean-field, Bethe, and marginal approximations](https://doi.org/10.1038/s41598-018-38246-3). *Scientific Reports*, 9, 1889.
- Schwöbel, S., Kiebel, S. J., & Marković, D. (2018). [Active inference, belief propagation, and the Bethe approximation](https://doi.org/10.1162/neco_a_01108). *Neural Computation*, 30(9), 2530–2567.
- Schwöbel, S., Marković, D., Smolka, M. N., & Kiebel, S. J. (2021). [Balancing control: A Bayesian interpretation of habitual and goal-directed behavior](https://doi.org/10.1016/j.jmp.2020.102472). *Journal of Mathematical Psychology*, 100, 102472.
- Schwöbel, S., Marković, D., Smolka, M. N., & Kiebel, S. J. (2024). [Joint modeling of choices and reaction times based on Bayesian contextual behavioral control](https://doi.org/10.1371/journal.pcbi.1012228). *PLOS Computational Biology*, 20(7), e1012228.
- Todorov, E. (2009). [Efficient computation of optimal actions](https://doi.org/10.1073/pnas.0710743106). *PNAS*, 106(28), 11478–11483.
