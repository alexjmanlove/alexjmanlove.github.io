// Wraps each table in a scroll container so wide equations don't overflow the page.
export const rehypeTableWrap = () => (tree) => {
  const walk = (node) => {
    node.children?.forEach((child, i) => {
      if (child.type === 'element' && child.tagName === 'table') {
        node.children[i] = { type: 'element', tagName: 'div', properties: { className: ['table-wrap'] }, children: [child] };
      } else walk(child);
    });
  };
  walk(tree);
};
