// Tags glossary symbols in maths with \htmlData{gl=<key>}{...} so the page can
// link them to their definitions. Matching is exact at the LaTeX token level:
// `\mathbf K` does not match inside `\mathbf K_*` or `\mathbf K_{**}`.

// Renders identically in maths mode, so treated as the same token.
const ALIAS = { '\\textbf': '\\mathbf', '\\bm': '\\boldsymbol' };
// Commands whose argument is text, a name or a length, not symbols.
const SKIP_ARG = new Set([
  '\\text', '\\textrm', '\\textit', '\\operatorname', '\\mathrm', '\\htmlData', '\\label', '\\tag',
  '\\begin', '\\end', '\\hspace', '\\vspace', '\\color',
]);
// A match must not be the argument of one of these (`x` is not `\mathbf x`).
const MODIFIER = /^\\(math[a-z]+|boldsymbol|bm|textbf|hat|tilde|bar|vec|dot|ddot|widehat|widetilde|overline)$/;

// Tokens with source offsets. `{X}` around a single token collapses to X.
export function tokenize(src) {
  const raw = [...src.matchAll(/\\[a-zA-Z]+|\\.|\s+|./gs)]
    .filter((m) => !/^\s/.test(m[0]))
    .map((m) => ({ t: ALIAS[m[0]] ?? m[0], start: m.index, end: m.index + m[0].length }));
  const out = [];
  for (let i = 0; i < raw.length; i++) {
    const [a, b, c] = [raw[i], raw[i + 1], raw[i + 2]];
    if (a.t === '{' && c?.t === '}' && b.t !== '{' && b.t !== '}') {
      out.push({ t: b.t, start: a.start, end: c.end });
      i += 2;
    } else out.push(a);
  }
  return out;
}

// Index just past the group starting at tokens[i] (a `{`), or i + 1 for a single token.
function skipGroup(tokens, i) {
  if (tokens[i]?.t !== '{') return i + 1;
  for (let depth = 0; i < tokens.length; i++) {
    if (tokens[i].t === '{') depth++;
    else if (tokens[i].t === '}' && --depth === 0) return i + 1;
  }
  return i;
}

// Rewrites `^a_b` as `_b^a` (identical output in TeX), so `K^T_*` matches `K_*`.
function subscriptFirst(src) {
  const tok = tokenize(src);
  let out = '';
  let at = 0;
  for (let i = 0; i < tok.length; i++) {
    if (tok[i].t !== '^') continue;
    const a = skipGroup(tok, i + 1);
    if (tok[a]?.t !== '_') continue;
    const b = skipGroup(tok, a + 1);
    const sup = src.slice(tok[i].start, tok[a - 1].end), sub = src.slice(tok[a].start, tok[b - 1].end);
    out += src.slice(at, tok[i].start) + sub + sup;
    at = tok[b - 1].end;
    i = b - 1;
  }
  return out + src.slice(at);
}

// entries: [{ key, tokens: string[] }], longest first.
export function tagMath(input, entries) {
  const src = subscriptFirst(input);
  const tok = tokenize(src);
  const spans = [];
  for (let i = 0; i < tok.length; ) {
    const t = tok[i].t;
    if (SKIP_ARG.has(t)) { i = skipGroup(tok, i + 1); continue; }
    if (t === '_' || t === '^') { i = skipGroup(tok, i + 1); continue; }
    const prev = tok[i - 1]?.t ?? '';
    const hit = MODIFIER.test(prev) ? null : entries.find(({ tokens }) =>
      tokens.every((s, k) => tok[i + k]?.t === s) && tok[i + tokens.length]?.t !== '_');
    if (hit) {
      // Keep a trailing superscript or prime inside the span, so `K_*^T` still stacks the T over the *.
      let j = i + hit.tokens.length;
      while (tok[j]?.t === '^' || tok[j]?.t === "'") j = tok[j].t === '^' ? skipGroup(tok, j + 1) : j + 1;
      spans.push({ key: hit.key, start: tok[i].start, end: tok[j - 1].end });
      i = j;
    } else i++;
  }
  let out = '';
  let at = 0;
  for (const s of spans) {
    // Outer braces keep it one argument: the span may be a collapsed `{N}` in `\frac{N}{2}`.
    out += src.slice(at, s.start) + `{\\htmlData{gl=${s.key}}{${src.slice(s.start, s.end)}}}`;
    at = s.end;
  }
  return out + src.slice(at);
}

export const glossaryEntries = (glossary = {}) =>
  Object.entries(glossary)
    .flatMap(([key, e]) => [e.tex].flat().map((tex) => ({ key, tokens: tokenize(tex).map((x) => x.t) })))
    .sort((a, b) => b.tokens.length - a.tokens.length);

// remark-math keeps the source in node.value and in a pre-built hast text child.
function setValue(node, value) {
  const old = node.value;
  node.value = value;
  const walk = (n) => {
    if (n.type === 'text' && n.value === old) n.value = value;
    n.children?.forEach(walk);
  };
  node.data?.hChildren?.forEach(walk);
}

// Must run after remark-math and before anything that copies node.value.
export const remarkGlossary = () => (tree, file) => {
  const entries = glossaryEntries(file.data.astro?.frontmatter?.glossary);
  if (!entries.length) return;
  const walk = (node) => {
    if (node.type === 'math' || node.type === 'inlineMath') setValue(node, tagMath(node.value, entries));
    node.children?.forEach(walk);
  };
  walk(tree);
};
