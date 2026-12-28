---
layout: default
title: Blog
permalink: /blog/
description: "Technical essays and research notes on probabilistic machine learning and decision-making under uncertainty."
---

<p class="prompt">ls -la blog/ --sort=date</p>

<p class="pub-meta">
Technical essays and research notes on probabilistic machine learning and decision-making under uncertainty.
</p>

{% assign series_posts = site.posts | where: "series", "actinf-mpc" | sort: "series_order" %}
{% if series_posts.size > 0 %}
<h2>series: active inference as model predictive control</h2>

<p class="pub-meta">
A four-part retrospective and synthesis motivated by Rafael Kaufmann's <em>Active Inference is Optimal Control</em> (2026), revisiting our Bethe active inference, multi-armed bandit, habit-learning, and neuronal message-passing papers through belief-space KL control.
</p>

<ul class="pub-list">
{% for part in site.data.series["actinf-mpc"].parts %}
  {% assign post = site.posts | where: "url", part.url | first %}
  {% if post %}
  <li class="pub">
    <p>
      <span class="pub-year">[{{ post.series_order }}]</span>
      <a class="post-link" href="{{ post.url }}">{{ post.title }}</a>
    </p>
    <p class="pub-meta">{{ post.date | date: "%Y-%m-%d" }}</p>
    {% if post.summary %}
      <p class="proj-desc">{{ post.summary }}</p>
    {% endif %}
  </li>
  {% else %}
  <li class="pub">
    <p>
      <span class="pub-year">[{{ part.order }}]</span>
      <span class="forthcoming">{{ part.short_title }} · forthcoming</span>
    </p>
  </li>
  {% endif %}
{% endfor %}
</ul>
{% endif %}

{% assign standalone_posts = site.posts | where_exp: "p", "p.series != 'actinf-mpc'" %}
{% if standalone_posts.size > 0 %}
<h2>other notes</h2>
<ul class="pub-list">
{% for post in standalone_posts %}
  <li class="pub">
    <p>
      <span class="pub-year">{{ post.date | date: "%Y-%m" }}</span>
      <a class="post-link" href="{{ post.url }}">{{ post.title }}</a>
    </p>
    {% if post.summary %}
      <p class="proj-desc">{{ post.summary }}</p>
    {% endif %}
  </li>
{% endfor %}
</ul>
{% endif %}
