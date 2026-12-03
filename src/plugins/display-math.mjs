// Kramdown renders a paragraph holding only `$$…$$` as display math; remark-math treats it as inline.
export const remarkDisplayMath = () => (tree, file) => {
  const src = String(file.value);
  tree.children = tree.children.map((node) => {
    const [m] = node.children ?? [];
    if (node.type !== 'paragraph' || node.children.length !== 1 || m.type !== 'inlineMath') return node;
    if (src.slice(m.position.start.offset, m.position.start.offset + 2) !== '$$') return node;
    // Same shape remark-math gives a fenced block, so rehype-katex renders it in display mode.
    return {
      type: 'math',
      value: m.value,
      data: {
        hName: 'pre',
        hChildren: [{
          type: 'element',
          tagName: 'code',
          properties: { className: ['language-math', 'math-display'] },
          children: [{ type: 'text', value: m.value }],
        }],
      },
    };
  });
};
