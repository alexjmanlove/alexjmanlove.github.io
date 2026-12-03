import { defineCollection } from 'astro:content';
import { glob } from 'astro/loaders';
import { z } from 'astro/zod';

const posts = defineCollection({
  // Keep Jekyll's URL shape: /posts/<filename without date>/ (case preserved).
  loader: glob({
    pattern: '*.{md,mdx}',
    base: './src/content/posts',
    generateId: ({ entry }) => entry.replace(/^\d{4}-\d{2}-\d{2}-/, '').replace(/\.mdx?$/, ''),
  }),
  schema: z.object({
    title: z.string(),
    description: z.string().optional(),
    date: z.coerce.date(),
    categories: z.array(z.string()).default([]),
    tags: z.array(z.string()).default([]),
    draft: z.boolean().default(false),
    // Notation: key -> symbol(s) in TeX, name, definition (may contain $...$).
    glossary: z
      .record(z.string().regex(/^\w+$/), z.object({ tex: z.union([z.string(), z.array(z.string())]), name: z.string(), def: z.string() }))
      .optional(),
  }),
});

export const collections = { posts };
