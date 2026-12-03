// Maps kramdown's trailing `{:.prompt-info}` line to a class on its blockquote.
const TAG = /\n?\{:\.prompt-(\w+)\}\s*$/;

export const remarkCallout = () => (tree) => {
  for (const node of tree.children) {
    if (node.type !== 'blockquote') continue;
    const last = node.children.at(-1)?.children?.at(-1);
    const m = last?.type === 'text' && TAG.exec(last.value);
    if (!m) continue;
    last.value = last.value.replace(TAG, '');
    node.data = { hProperties: { className: ['callout', `callout-${m[1]}`] } };
  }
};
