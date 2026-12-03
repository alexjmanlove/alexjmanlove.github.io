import { getCollection, type CollectionEntry } from 'astro:content';

export type Post = CollectionEntry<'posts'>;

/** Published posts, newest first. Drafts show only in `astro dev`. */
export async function published() {
  const posts = await getCollection('posts', (p) => import.meta.env.DEV || !p.data.draft);
  return posts.sort((a, b) => b.data.date.valueOf() - a.data.date.valueOf());
}

export const readingTime = (post: Post) =>
  Math.max(1, Math.round((post.body ?? '').split(/\s+/).length / 220));

export const formatDate = (d: Date) =>
  d.toLocaleDateString('en-GB', { day: 'numeric', month: 'short', year: 'numeric', timeZone: 'UTC' });

export const postUrl = (post: Post) => `/posts/${post.id}/`;

export const tagUrl = (tag: string) => `/tags/#${tag.replace(/\s+/g, '-')}`;

// Front-matter descriptions may hold [text](url) links; author-controlled, so plain replacement is safe.
export const inlineLinks = (s: string) => s.replace(/\[([^\]]+)\]\(([^)]+)\)/g, '<a href="$2">$1</a>');
export const stripLinks = (s: string) => s.replace(/\[([^\]]+)\]\([^)]+\)/g, '$1');
