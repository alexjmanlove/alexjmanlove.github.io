import { useMemo, useRef, useState } from 'react';
import { Digit, LatentMap, N, decode, encode, fit, original } from '../lib/digits';

// Draw a digit on an 8x8 grid; each model encodes it to a latent point and decodes it back.

const D = 200; // drawing grid size in px (viewBox)
const START = fit.labels.indexOf(3);

export default function DigitsDraw({ children }: { children?: React.ReactNode }) {
  const [img, setImg] = useState(() => original(START));
  const [mode, setMode] = useState<'draw' | 'erase'>('draw');
  const [example, setExample] = useState(START);
  const svg = useRef<SVGSVGElement>(null);
  const painting = useRef(false);

  const zp = useMemo(() => encode('pca', img), [img]);
  const zg = useMemo(() => encode('gplvm', img), [img]);
  const rp = useMemo(() => decode('pca', zp), [zp]);
  const rg = useMemo(() => decode('gplvm', zg), [zg]);

  // Brush: full value on the cell under the pointer, a soft edge on its four neighbours.
  const paint = (e: React.PointerEvent) => {
    const q = new DOMPoint(e.clientX, e.clientY).matrixTransform(svg.current!.getScreenCTM()!.inverse());
    const c = Math.floor(q.x / (D / 8)), r = Math.floor(q.y / (D / 8));
    if (c < 0 || c > 7 || r < 0 || r > 7) return;
    setImg((cur) => {
      const next = [...cur];
      const set = (rr: number, cc: number, v: number) => {
        if (rr < 0 || rr > 7 || cc < 0 || cc > 7) return;
        const p = rr * 8 + cc;
        next[p] = mode === 'draw' ? Math.max(next[p], v) : Math.min(next[p], 1 - v);
      };
      set(r, c, 1);
      [[r - 1, c], [r + 1, c], [r, c - 1], [r, c + 1]].forEach(([rr, cc]) => set(rr, cc, 0.35));
      return next;
    });
  };
  const nextExample = () => {
    const i = (example + 37) % N; // step through the classes in a fixed, varied order
    setExample(i);
    setImg(original(i));
  };

  return (
    <figure className="gp-demo">
      <header className="gp-title">
        <h4>Draw a Digit</h4>
        <p>Each model encodes your drawing to its latent space, then decodes it back</p>
      </header>
      <div className="gp-toolbar">
        <div className="gp-kernels" role="group" aria-label="Brush">
          <button aria-pressed={mode === 'draw'} onClick={() => setMode('draw')}>Draw</button>
          <button aria-pressed={mode === 'erase'} onClick={() => setMode('erase')}>Erase</button>
        </div>
        <div className="gp-kernels">
          <button onClick={() => setImg(Array(64).fill(0))}>Clear</button>
          <button onClick={nextExample}>Example</button>
        </div>
      </div>

      <div className="gp-triptych">
        <div>
          <svg ref={svg} className="gp-decoded gp-draw" viewBox={`0 0 ${D} ${D}`} role="img" aria-label="Drawing grid"
            onPointerDown={(e) => { painting.current = true; e.currentTarget.setPointerCapture(e.pointerId); paint(e); }}
            onPointerMove={(e) => painting.current && paint(e)}
            onPointerUp={() => (painting.current = false)} onPointerCancel={() => (painting.current = false)}>
            {img.map((v, p) => (
              <rect key={p} className="gp-draw-cell" x={(p % 8) * (D / 8)} y={Math.floor(p / 8) * (D / 8)} width={D / 8} height={D / 8}
                style={{ fill: `color-mix(in srgb, var(--fg) ${Math.round(100 * v)}%, var(--surface))` }} />
            ))}
          </svg>
          <p className="gp-panel-label">Your drawing</p>
        </div>
        <div><Digit px={rp} label="PCA reconstruction" /><p className="gp-panel-label">PCA reconstruction</p></div>
        <div><Digit px={rg} label="GPLVM reconstruction" /><p className="gp-panel-label">GPLVM reconstruction</p></div>
      </div>

      <div className="gp-panels">
        <div><LatentMap model="pca" markers={[zp]} label="Where the drawing lands in the PCA latent space" /><p className="gp-panel-label">PCA latent space</p></div>
        <div><LatentMap model="gplvm" markers={[zg]} label="Where the drawing lands in the GPLVM latent space" /><p className="gp-panel-label">GPLVM latent space</p></div>
      </div>
      <figcaption>{children}</figcaption>
    </figure>
  );
}
