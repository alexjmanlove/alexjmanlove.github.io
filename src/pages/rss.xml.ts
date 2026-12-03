import rss from '@astrojs/rss';
import type { APIContext } from 'astro';
import { postUrl, published, stripLinks } from '../lib/posts';
import { SITE_TITLE } from '../consts';

export async function GET(context: APIContext) {
  return rss({
    title: SITE_TITLE,
    description: 'A low-key blog for machine learning, maths and other random stuff.',
    site: context.site!,
    items: (await published()).map((p) => ({
      title: p.data.title,
      pubDate: p.data.date,
      description: p.data.description && stripLinks(p.data.description),
      link: postUrl(p),
    })),
  });
}
