// Makes the plain-text URLs that rehype-citation prints in bibliography entries clickable.
const URL_RE = /(https?:\/\/[^\s<]+[^\s<.,;)])/; // no `g`: .test() on a global regex is stateful

export const rehypeLinkRefs = () => (tree) => {
  const walk = (node, inEntry) => {
    inEntry ||= node.properties?.className?.includes?.('csl-entry');
    node.children = node.children?.flatMap((child) => {
      if (!(inEntry && child.type === 'text' && URL_RE.test(child.value))) return [walk(child, inEntry)];
      return child.value.split(URL_RE).map((part, i) =>
        i % 2 ? { type: 'element', tagName: 'a', properties: { href: part }, children: [{ type: 'text', value: part }] }
              : { type: 'text', value: part });
    });
    return node;
  };
  walk(tree, false);
};
