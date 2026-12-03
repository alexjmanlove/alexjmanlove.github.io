# alexjmanlove.github.io

Personal blog on machine learning, maths and other things. Built with [Astro](https://astro.build), deployed to GitHub Pages by `.github/workflows/deploy.yml` on every push to `main`.

## Develop

```sh
npm install
npm run dev      # http://localhost:4321 (drafts visible)
npm run build    # static site in dist/
```

## Writing

- Posts live in `src/content/posts/` as `.md` or `.mdx` (MDX can embed React components).
- Front matter: `title`, `date`, `description`, `categories`, `tags`, and optionally `draft: true`.
- Maths: `$inline$` and `$$display$$`, rendered at build time by KaTeX.
- Citations: add BibTeX to `src/content/references.bib`, cite with `[@key]` or `@key`, and end the post with `## References` followed by `[^ref]`.
- Footnotes: `text[^id]` with `[^id]: note`.
- Callouts: a blockquote followed by `{:.prompt-info}`, `-tip`, `-warning` or `-danger` (escape the brace as `\{` in MDX).
