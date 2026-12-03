// @ts-check
import { defineConfig } from 'astro/config';
import mdx from '@astrojs/mdx';
import react from '@astrojs/react';
import sitemap from '@astrojs/sitemap';
import { unified, rehypeHeadingIds } from '@astrojs/markdown-remark';
import remarkMath from 'remark-math';
import rehypeKatex from 'rehype-katex';
import rehypeCitation from 'rehype-citation';
import rehypeAutolinkHeadings from 'rehype-autolink-headings';
import { remarkCallout } from './src/plugins/callout.mjs';
import { remarkDisplayMath } from './src/plugins/display-math.mjs';
import { remarkGlossary } from './src/plugins/glossary.mjs';
import { rehypeTableWrap } from './src/plugins/table-wrap.mjs';
import { rehypeLinkRefs } from './src/plugins/link-refs.mjs';

export default defineConfig({
  site: 'https://alexjmanlove.github.io',
  integrations: [mdx(), react(), sitemap()],
  devToolbar: { enabled: false },
  // Old Chirpy URLs.
  redirects: { '/archives': '/archive', '/categories': '/tags', '/about': '/' },
  markdown: {
    processor: unified({
      remarkPlugins: [remarkMath, remarkGlossary, remarkDisplayMath, remarkCallout],
      rehypePlugins: [
        [rehypeCitation, {
          bibliography: 'src/content/references.bib',
          csl: 'apa',
          linkCitations: true,
          showTooltips: true,
        }],
        rehypeLinkRefs,
        // \htmlData is the only HTML extension allowed; remarkGlossary emits it.
        [rehypeKatex, {
          trust: (ctx) => ctx.command === '\\htmlData',
          strict: (code) => (code === 'htmlExtension' ? 'ignore' : 'warn'),
        }],
        rehypeTableWrap,
        rehypeHeadingIds,
        [rehypeAutolinkHeadings, {
          behavior: 'append',
          properties: { className: ['anchor'], ariaHidden: 'true', tabIndex: -1 },
          content: { type: 'text', value: '#' },
        }],
      ],
    }),
    shikiConfig: { themes: { light: 'github-light', dark: 'github-dark-dimmed' } },
  },
});
