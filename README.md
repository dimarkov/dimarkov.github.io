# dimarkov.github.io

Personal website for Dimitrije Marković — independent researcher, ML/AI consultant.

Live at <https://di.markov.icu>.

## Stack

- [Jekyll](https://jekyllrb.com/) on GitHub Pages (custom terminal-aesthetic layout, no external theme)
- SCSS partials in `_sass/` compiled via `css/style.scss`
- `_data/publications.yml` + `_data/projects.yml` as structured content sources
- `.github/workflows/sync-stars.yml` refreshes project `stars`, `language`, and `last_commit` weekly via `uv` (PEP 723 inline deps)

## Local development

```bash
bundle config set --local path vendor/bundle
bundle install
bundle exec jekyll serve --livereload
# → http://localhost:4000
```

## Content updates

- **Home & consulting copy:** edit `index.md` and `consulting.md` directly (profile links live in `_config.yml`).
- **Publications:** add or update entries in `_data/publications.yml` (kept newest-first; `publications.md` computes the total count automatically, while h-index and citation counts in its header are updated manually).
- **Projects:** edit `_data/projects.yml`. Manual fields (`repo`, `name`, `description`) are preserved; `stars`, `language`, and `last_commit` auto-refresh weekly or on manual dispatch of `.github/workflows/sync-stars.yml`.
- **Blog posts:** edit Markdown files in `_posts/` (series order lives in `_data/series.yml`). Unpublished drafts for forthcoming parts live on a local-only branch (`drafts/actinf-mpc-parts`); preview them locally by switching to that branch and running `bundle exec jekyll serve --livereload --unpublished --future`, and release the next part on `master` by checking out its post and figures, setting `published: true` (and updating `date:`).

## Sync script tests

The Python script that refreshes GitHub project metadata has unit tests. Run them with `uv`:

```bash
uv run .github/scripts/test_sync_stars.py
```
