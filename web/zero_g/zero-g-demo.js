import init, { predict_angle, true_angle, simulate_hit } from './pkg/zero_g_wasm.js';

const wasmReady = init();

const MODELS = [
  { id: 0, label: 'SGD 16×16' },
  { id: 1, label: 'Adam 16×16' },
  { id: 2, label: 'Adam 32×32' },
];

const MODEL_ALIASES = {
  sgd: 0,
  sgd16: 0,
  'sgd-16': 0,
  '0': 0,
  adam16: 1,
  'adam-16': 1,
  adam: 1,
  '1': 1,
  adam32: 2,
  'adam-32': 2,
  '2': 2,
};

function resolveModelId(raw) {
  if (raw === null || raw === undefined) return 0;
  const key = String(raw).trim().toLowerCase();
  return Object.prototype.hasOwnProperty.call(MODEL_ALIASES, key)
    ? MODEL_ALIASES[key]
    : 0;
}

const GRID_MAX = 180;
const LAUNCHER_X = 90;
const LAUNCHER_Y = 0;

function clampInt(val, min, max) {
  return Math.max(min, Math.min(max, Math.round(val)));
}

function randomTarget() {
  return {
    x: Math.floor(Math.random() * 181),
    y: 1 + Math.floor(Math.random() * 180),
  };
}

/**
 * Mirrors the exact dt = 0.1 ray-march in zero_g_wasm/src/lib.rs
 * so the visual impact/exit point matches the Rust hitbox.
 */
function traceRay(predDeg, tx, ty) {
  const rad = (predDeg * Math.PI) / 180;
  const cosR = Math.cos(rad);
  const sinR = Math.sin(rad);
  let t = 0.0;

  while (t < 1000) {
    const mx = LAUNCHER_X + t * cosR;
    const my = t * sinR;

    if (Math.abs(mx - tx) < 1.0 && Math.abs(my - ty) < 1.0) {
      return { endX: mx, endY: my, dist: t };
    }
    if (my > GRID_MAX || mx < 0.0 || mx > GRID_MAX) {
      return {
        endX: Math.max(0, Math.min(GRID_MAX, mx)),
        endY: Math.max(0, Math.min(GRID_MAX, my)),
        dist: t,
      };
    }
    t += 0.1;
  }

  return { endX: LAUNCHER_X, endY: LAUNCHER_Y, dist: 0 };
}

const TEMPLATE = document.createElement('template');
TEMPLATE.innerHTML = `
<style>
  :host {
    display: block;
    width: 100%;
    max-width: 680px;
    margin: 16px auto;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    box-sizing: border-box;
    -webkit-font-smoothing: antialiased;
  }

  :host([embed]) {
    max-width: 100%;
    margin: 0;
  }

  *, *::before, *::after {
    box-sizing: border-box;
  }

  .root {
    --bg: #232136;
    --surface: #2a273f;
    --overlay: #393552;
    --border: #44415a;
    --muted: #6e6a86;
    --subtle: #908caa;
    --text: #e0def4;
    --accent: #c4a7e7;
    --accent-fade: rgba(196, 167, 231, 0.08);
    --gold: #f6c177;
    --hit: #9ccfd8;
    --hit-text: #9ccfd8;
    --hit-dim: rgba(156, 207, 216, 0.14);
    --miss: #eb6f92;
    --miss-dim: rgba(235, 111, 146, 0.14);
    --ref-line: rgba(110, 106, 134, 0.45);
    --grid: rgba(68, 65, 90, 0.55);
    --grid-axis: #44415a;

    background: var(--bg);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 16px;
    display: flex;
    flex-direction: column;
    gap: 14px;
  }

  :host([embed]) .root {
    border: none;
    border-radius: 0;
    box-shadow: none;
    padding: 12px 16px;
  }

  :host([theme="light"]) .root,
  .root[data-theme="light"] {
    --bg: #faf4ed;
    --surface: #fffaf3;
    --overlay: #f2e9e1;
    --border: #dfdad9;
    --muted: #9893a5;
    --subtle: #797593;
    --text: #575279;
    --accent: #286983;
    --accent-fade: rgba(40, 105, 131, 0.08);
    --gold: #ea9d34;
    --hit: #56949f;
    --hit-text: #286983;
    --hit-dim: rgba(86, 148, 159, 0.14);
    --miss: #b4637a;
    --miss-dim: rgba(180, 99, 122, 0.14);
    --ref-line: rgba(152, 147, 165, 0.45);
    --grid: rgba(223, 218, 217, 0.75);
    --grid-axis: #dfdad9;
  }

  .sidebar {
    display: contents;
  }

  .toolbar {
    order: 1;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
  }

  .model-badge {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    background: var(--overlay);
    border: 1px solid var(--border);
    border-radius: 999px;
    padding: 5px 11px;
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 11.5px;
    font-weight: 600;
    color: var(--text);
    white-space: nowrap;
    user-select: none;
  }

  .model-dot {
    width: 6px;
    height: 6px;
    border-radius: 50%;
    background: var(--accent);
    flex-shrink: 0;
  }

  .actions {
    display: inline-flex;
    align-items: center;
    gap: 6px;
  }

  .icon-btn {
    appearance: none;
    width: 30px;
    height: 30px;
    padding: 0;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    background: var(--surface);
    color: var(--subtle);
    border: 1px solid var(--border);
    border-radius: 8px;
    cursor: pointer;
    transition: background 140ms ease, color 140ms ease, border-color 140ms ease;
  }

  .icon-btn:hover {
    background: var(--overlay);
    color: var(--text);
  }

  .icon-btn[data-active="true"] {
    color: var(--accent);
  }

  .icon-btn svg {
    display: block;
  }

  .canvas-wrap {
    order: 2;
    position: relative;
    width: 100%;
    aspect-ratio: 1 / 1;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    overflow: hidden;
  }

  canvas {
    display: block;
    width: 100%;
    height: 100%;
    cursor: crosshair;
    touch-action: manipulation;
  }

  .footer {
    order: 3;
    border-top: 1px solid var(--border);
    padding-top: 12px;
    display: flex;
    flex-direction: column;
    gap: 8px;
    font-variant-numeric: tabular-nums;
  }

  .footer-row1 {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 8px 16px;
  }

  .footer-group {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    white-space: nowrap;
  }

  .f-right {
    display: inline-flex;
    align-items: center;
    gap: 8px;
  }

  .angles-label {
    display: none;
  }

  .f-label {
    font-size: 10.5px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--muted);
  }

  .f-val {
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 12.5px;
    font-weight: 600;
    color: var(--text);
  }

  .badge {
    display: inline-flex;
    align-items: center;
    padding: 2px 7px;
    border-radius: 999px;
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 10.5px;
    font-weight: 700;
    letter-spacing: 0.05em;
  }

  .badge[data-state="hit"] {
    background: var(--hit-dim);
    color: var(--hit-text);
  }

  .badge[data-state="miss"] {
    background: var(--miss-dim);
    color: var(--miss);
  }

  .badge[data-state="none"] {
    background: var(--overlay);
    color: var(--muted);
  }

  .footer-row2 {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 6px 10px;
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 12px;
  }

  .metric {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    white-space: nowrap;
  }

  .m-label {
    font-size: 10.5px;
    font-weight: 600;
    letter-spacing: 0.05em;
    color: var(--muted);
  }

  .m-val {
    font-weight: 600;
    color: var(--text);
  }

  .sep {
    color: var(--border);
    user-select: none;
  }

  .hint {
    order: 4;
    font-size: 11px;
    color: var(--muted);
    text-align: center;
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    padding-top: 2px;
  }

  @media (min-width: 560px) {
    .root {
      display: grid;
      grid-template-columns: minmax(0, 380px) minmax(215px, 1fr);
      gap: 16px;
      align-items: stretch;
    }

    .canvas-wrap {
      order: 0;
      grid-column: 1;
      grid-row: 1;
      max-width: 380px;
      align-self: center;
    }

    .sidebar {
      display: flex;
      flex-direction: column;
      gap: 12px;
      grid-column: 2;
      grid-row: 1;
      min-width: 0;
    }

    .toolbar,
    .footer,
    .hint {
      order: 0;
    }

    .footer {
      border-top: 1px solid var(--border);
      padding-top: 0;
      gap: 0;
    }

    .footer-row1 {
      flex-direction: column;
      align-items: stretch;
      gap: 0;
    }

    .footer-group {
      display: flex;
      justify-content: space-between;
      align-items: center;
      padding: 9px 0;
      border-bottom: 1px solid var(--border);
    }

    .angles-label {
      display: block;
      margin-bottom: 2px;
    }

    .footer-row2 {
      flex-direction: column;
      align-items: stretch;
      gap: 6px;
      padding: 9px 0;
      border-bottom: 1px solid var(--border);
    }

    .metric {
      display: flex;
      justify-content: space-between;
      align-items: center;
      width: 100%;
    }

    .sep {
      display: none;
    }

    .hint {
      margin-top: auto;
      text-align: left;
      padding-top: 4px;
      line-height: 1.4;
    }
  }
</style>

<div class="root" part="root">
  <div class="canvas-wrap">
    <canvas></canvas>
  </div>

  <div class="sidebar">
    <div class="toolbar">
      <div class="model-badge" aria-label="Active model">
        <span class="model-dot" aria-hidden="true"></span>
        <span data-field="model-label">SGD 16×16</span>
      </div>
      <div class="actions">
        <button class="icon-btn" data-action="auto" data-active="true" title="Pause auto-fire" aria-label="Pause auto-fire">
          <svg width="14" height="14" viewBox="0 0 16 16" fill="currentColor" aria-hidden="true">
            <rect x="3.5" y="2.5" width="3" height="11" rx="1"/>
            <rect x="9.5" y="2.5" width="3" height="11" rx="1"/>
          </svg>
        </button>
        <button class="icon-btn" data-action="reset" title="Reset score" aria-label="Reset score">
          <svg width="14" height="14" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
            <path d="M3.5 6.5A5 5 0 1 1 4.4 11.5"/>
            <path d="M3.5 3v3.5H7"/>
          </svg>
        </button>
      </div>
    </div>

    <div class="footer">
      <div class="footer-row1">
        <div class="footer-group">
          <span class="f-label">Target</span>
          <span class="f-right">
            <span class="f-val" data-field="target">(—, —)</span>
            <span class="badge" data-field="badge" data-state="none">—</span>
          </span>
        </div>
        <div class="footer-group">
          <span class="f-label">Score</span>
          <span class="f-val" data-field="score">0 / 0</span>
        </div>
      </div>
      <div class="footer-row2">
        <span class="f-label angles-label">Angles</span>
        <span class="metric"><span class="m-label">TRUE</span><span class="m-val" data-field="true-deg">—°</span></span>
        <span class="sep" aria-hidden="true">·</span>
        <span class="metric"><span class="m-label">PRED</span><span class="m-val" data-field="pred-deg">—°</span></span>
        <span class="sep" aria-hidden="true">·</span>
        <span class="metric"><span class="m-label">Δ</span><span class="m-val" data-field="err-deg">—°</span></span>
      </div>
    </div>

    <div class="hint">Click anywhere on the grid to aim &amp; fire</div>
  </div>
</div>
`;

export class ZeroGDemo extends HTMLElement {
  static get observedAttributes() {
    return ['theme', 'model'];
  }

  constructor() {
    super();
    this.attachShadow({ mode: 'open' });
    this.shadowRoot.appendChild(TEMPLATE.content.cloneNode(true));

    this._root = this.shadowRoot.querySelector('.root');
    this._canvas = this.shadowRoot.querySelector('canvas');
    this._ctx = this._canvas.getContext('2d');

    this._modelLabel = this.shadowRoot.querySelector('[data-field="model-label"]');
    this._autoBtn = this.shadowRoot.querySelector('[data-action="auto"]');
    this._resetBtn = this.shadowRoot.querySelector('[data-action="reset"]');

    this._fields = {
      target: this.shadowRoot.querySelector('[data-field="target"]'),
      trueDeg: this.shadowRoot.querySelector('[data-field="true-deg"]'),
      predDeg: this.shadowRoot.querySelector('[data-field="pred-deg"]'),
      errDeg: this.shadowRoot.querySelector('[data-field="err-deg"]'),
      badge: this.shadowRoot.querySelector('[data-field="badge"]'),
      score: this.shadowRoot.querySelector('[data-field="score"]'),
    };

    this._modelId = 0;
    this._auto = true;
    this._hits = 0;
    this._total = 0;
    this._lastVerdict = null;
    this._wasmLoaded = false;

    this._shot = null;
    this._rafId = null;
    this._nextTimerId = null;
    this._geom = { originX: 28, originY: 14, gridSize: 180, width: 220, height: 220 };

    this._mediaQuery = window.matchMedia('(prefers-color-scheme: dark)');
    this._onMediaChange = () => this._syncTheme();
    this._resizeObserver = new ResizeObserver(() => this._resizeCanvas());
  }

  connectedCallback() {
    this._syncTheme();
    this._syncModelFromAttr();
    this._mediaQuery.addEventListener('change', this._onMediaChange);
    this._resizeObserver.observe(this._canvas.parentElement);

    this._autoBtn.addEventListener('click', () => {
      this._auto = !this._auto;
      this._autoBtn.dataset.active = String(this._auto);
      this._syncAutoButton();
      if (this._auto && !this._rafId && !this._nextTimerId && this._wasmLoaded) {
        this._scheduleNext(250);
      } else if (!this._auto && this._nextTimerId) {
        clearTimeout(this._nextTimerId);
        this._nextTimerId = null;
      }
    });

    this._resetBtn.addEventListener('click', () => {
      this._resetScore();
    });

    this._canvas.addEventListener('pointerdown', (e) => {
      if (!this._wasmLoaded) return;
      const rect = this._canvas.getBoundingClientRect();
      const px = e.clientX - rect.left;
      const py = e.clientY - rect.top;
      const { originX, originY, gridSize } = this._geom;
      const gx = clampInt(((px - originX) / gridSize) * GRID_MAX, 0, GRID_MAX);
      const gy = clampInt((1 - (py - originY) / gridSize) * GRID_MAX, 1, GRID_MAX);
      this._fireTarget({ x: gx, y: gy });
    });

    this._resizeCanvas();

    wasmReady.then(() => {
      this._wasmLoaded = true;
      if (this.isConnected) {
        this._fireTarget(randomTarget());
      }
    });
  }

  disconnectedCallback() {
    this._cancelTimers();
    this._mediaQuery.removeEventListener('change', this._onMediaChange);
    this._resizeObserver.disconnect();
  }

  attributeChangedCallback(name, oldVal, newVal) {
    if (oldVal === newVal) return;
    if (name === 'theme') {
      this._syncTheme();
    } else if (name === 'model') {
      this._syncModelFromAttr();
      if (this._wasmLoaded && this.isConnected) {
        this._resetScore();
        this._fireTarget(randomTarget());
      }
    }
  }

  resolvedTheme() {
    const attr = (this.getAttribute('theme') || '').trim().toLowerCase();
    if (attr === 'light' || attr === 'dawn') return 'light';
    if (attr === 'dark' || attr === 'moon') return 'dark';
    return this._mediaQuery.matches ? 'dark' : 'light';
  }

  _syncTheme() {
    this._root.dataset.theme = this.resolvedTheme();
    this._draw();
  }

  _syncModelFromAttr() {
    this._modelId = resolveModelId(this.getAttribute('model'));
    this._updateModelBadge();
  }

  _updateModelBadge() {
    if (this._modelLabel) {
      this._modelLabel.textContent = MODELS[this._modelId].label;
    }
  }

  _syncAutoButton() {
    const label = this._auto ? 'Pause auto-fire' : 'Resume auto-fire';
    this._autoBtn.title = label;
    this._autoBtn.setAttribute('aria-label', label);
    this._autoBtn.innerHTML = this._auto
      ? '<svg width="14" height="14" viewBox="0 0 16 16" fill="currentColor" aria-hidden="true"><rect x="3.5" y="2.5" width="3" height="11" rx="1"/><rect x="9.5" y="2.5" width="3" height="11" rx="1"/></svg>'
      : '<svg width="14" height="14" viewBox="0 0 16 16" fill="currentColor" aria-hidden="true"><path d="M4.5 2.75a.75.75 0 0 1 1.14-.64l8 5.25a.75.75 0 0 1 0 1.28l-8 5.25a.75.75 0 0 1-1.14-.64V2.75Z"/></svg>';
  }

  _cancelTimers() {
    if (this._rafId !== null) {
      cancelAnimationFrame(this._rafId);
      this._rafId = null;
    }
    if (this._nextTimerId !== null) {
      clearTimeout(this._nextTimerId);
      this._nextTimerId = null;
    }
  }

  _resetScore() {
    this._hits = 0;
    this._total = 0;
    this._lastVerdict = null;
    this._renderScore();
  }

  _renderScore() {
    const pct = this._total > 0 ? ((this._hits / this._total) * 100).toFixed(1) : null;
    this._fields.score.textContent =
      pct !== null ? `${this._hits} / ${this._total} (${pct}%)` : '0 / 0';

    if (this._lastVerdict === true) {
      this._fields.badge.textContent = 'HIT';
      this._fields.badge.dataset.state = 'hit';
    } else if (this._lastVerdict === false) {
      this._fields.badge.textContent = 'MISS';
      this._fields.badge.dataset.state = 'miss';
    } else {
      this._fields.badge.textContent = '—';
      this._fields.badge.dataset.state = 'none';
    }
  }

  _fireTarget(target) {
    this._cancelTimers();

    const predDeg = predict_angle(this._modelId, target.x, target.y);
    const trueDeg = true_angle(target.x, target.y);
    const isHit = simulate_hit(this._modelId, target.x, target.y);
    const ray = traceRay(predDeg, target.x, target.y);

    const flightMs = Math.max(450, Math.min(700, (ray.dist / 180) * 650));
    const burstMs = 360;

    this._shot = {
      tx: target.x,
      ty: target.y,
      predDeg,
      trueDeg,
      isHit,
      endX: ray.endX,
      endY: ray.endY,
      flightMs,
      burstMs,
      scored: false,
      startTime: performance.now(),
    };

    this._fields.target.textContent = `(${target.x}, ${target.y})`;
    this._fields.trueDeg.textContent = `${trueDeg.toFixed(2)}°`;
    this._fields.predDeg.textContent = `${predDeg.toFixed(2)}°`;
    this._fields.errDeg.textContent = `${Math.abs(predDeg - trueDeg).toFixed(2)}°`;

    const step = (now) => {
      if (!this._shot) return;
      const elapsed = now - this._shot.startTime;

      if (elapsed >= this._shot.flightMs && !this._shot.scored) {
        this._shot.scored = true;
        this._total += 1;
        if (this._shot.isHit) this._hits += 1;
        this._lastVerdict = this._shot.isHit;
        this._renderScore();
      }

      this._draw(now);

      if (elapsed < this._shot.flightMs + this._shot.burstMs) {
        this._rafId = requestAnimationFrame(step);
      } else {
        this._rafId = null;
        if (this._auto) {
          this._scheduleNext(500);
        }
      }
    };

    this._rafId = requestAnimationFrame(step);
  }

  _scheduleNext(delayMs) {
    if (this._nextTimerId !== null) clearTimeout(this._nextTimerId);
    this._nextTimerId = setTimeout(() => {
      this._nextTimerId = null;
      if (this._auto && this.isConnected && this._wasmLoaded) {
        this._fireTarget(randomTarget());
      }
    }, delayMs);
  }

  _resizeCanvas() {
    const wrap = this._canvas.parentElement;
    if (!wrap) return;
    const rect = wrap.getBoundingClientRect();
    const size = Math.max(120, Math.floor(rect.width));
    const dpr = window.devicePixelRatio || 1;

    this._canvas.width = Math.round(size * dpr);
    this._canvas.height = Math.round(size * dpr);
    this._ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    const padLeft = 30;
    const padRight = 14;
    const padTop = 14;
    const padBottom = 28;
    const gridSize = Math.max(60, Math.min(size - padLeft - padRight, size - padTop - padBottom));
    const originX = padLeft + (size - padLeft - padRight - gridSize) / 2;
    const originY = padTop + (size - padTop - padBottom - gridSize) / 2;

    this._geom = { originX, originY, gridSize, width: size, height: size };
    this._draw();
  }

  _toCanvas(gx, gy) {
    const { originX, originY, gridSize } = this._geom;
    return {
      x: originX + (gx / GRID_MAX) * gridSize,
      y: originY + (1 - gy / GRID_MAX) * gridSize,
    };
  }

  _getThemeColors() {
    const cs = getComputedStyle(this._root);
    return {
      surface: cs.getPropertyValue('--surface').trim(),
      overlay: cs.getPropertyValue('--overlay').trim(),
      border: cs.getPropertyValue('--border').trim(),
      grid: cs.getPropertyValue('--grid').trim(),
      gridAxis: cs.getPropertyValue('--grid-axis').trim(),
      muted: cs.getPropertyValue('--muted').trim(),
      subtle: cs.getPropertyValue('--subtle').trim(),
      text: cs.getPropertyValue('--text').trim(),
      accent: cs.getPropertyValue('--accent').trim(),
      accentFade: cs.getPropertyValue('--accent-fade').trim(),
      gold: cs.getPropertyValue('--gold').trim(),
      hit: cs.getPropertyValue('--hit').trim(),
      miss: cs.getPropertyValue('--miss').trim(),
      refLine: cs.getPropertyValue('--ref-line').trim(),
    };
  }

  _draw(now = performance.now()) {
    const ctx = this._ctx;
    const { originX, originY, gridSize, width, height } = this._geom;
    if (!ctx || width <= 0) return;

    const c = this._getThemeColors();
    ctx.clearRect(0, 0, width, height);

    // Grid lines every 30 units
    ctx.lineWidth = 1;
    for (let v = 0; v <= GRID_MAX; v += 30) {
      const p = this._toCanvas(v, v);
      ctx.strokeStyle = v === 0 || v === GRID_MAX ? c.gridAxis : c.grid;

      ctx.beginPath();
      ctx.moveTo(p.x, originY);
      ctx.lineTo(p.x, originY + gridSize);
      ctx.stroke();

      ctx.beginPath();
      ctx.moveTo(originX, p.y);
      ctx.lineTo(originX + gridSize, p.y);
      ctx.stroke();
    }

    // Axis labels (0, 90, 180)
    ctx.fillStyle = c.muted;
    ctx.font = '10px ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    [0, 90, 180].forEach((v) => {
      const p = this._toCanvas(v, 0);
      ctx.fillText(String(v), p.x, originY + gridSize + 8);
    });

    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    [0, 90, 180].forEach((v) => {
      const p = this._toCanvas(0, v);
      ctx.fillText(String(v), originX - 7, p.y);
    });

    const launchPt = this._toCanvas(LAUNCHER_X, LAUNCHER_Y);
    const barrelLen = 20;
    const shot = this._shot;
    const barrelDeg = shot ? shot.predDeg : 90;
    const barrelRad = (-barrelDeg * Math.PI) / 180;
    const muzzleX = launchPt.x + Math.cos(barrelRad) * barrelLen;
    const muzzleY = launchPt.y + Math.sin(barrelRad) * barrelLen;

    if (shot) {
      const targetPt = this._toCanvas(shot.tx, shot.ty);
      const endPt = this._toCanvas(shot.endX, shot.endY);

      // Faint dashed true-angle reference line
      ctx.save();
      ctx.setLineDash([4, 4]);
      ctx.strokeStyle = c.refLine;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(launchPt.x, launchPt.y);
      ctx.lineTo(targetPt.x, targetPt.y);
      ctx.stroke();
      ctx.restore();

      // Target marker (hitbox square + reticle in gold)
      const unitPx = gridSize / GRID_MAX;
      const boxHalf = Math.max(3, unitPx);
      ctx.save();
      ctx.strokeStyle = c.gold;
      ctx.fillStyle = c.gold;
      ctx.lineWidth = 1.25;
      ctx.globalAlpha = 0.2;
      ctx.fillRect(targetPt.x - boxHalf, targetPt.y - boxHalf, boxHalf * 2, boxHalf * 2);
      ctx.globalAlpha = 1;
      ctx.strokeRect(targetPt.x - boxHalf, targetPt.y - boxHalf, boxHalf * 2, boxHalf * 2);

      const ret = boxHalf + 4;
      ctx.beginPath();
      ctx.moveTo(targetPt.x - ret, targetPt.y);
      ctx.lineTo(targetPt.x - boxHalf - 1, targetPt.y);
      ctx.moveTo(targetPt.x + boxHalf + 1, targetPt.y);
      ctx.lineTo(targetPt.x + ret, targetPt.y);
      ctx.moveTo(targetPt.x, targetPt.y - ret);
      ctx.lineTo(targetPt.x, targetPt.y - boxHalf - 1);
      ctx.moveTo(targetPt.x, targetPt.y + boxHalf + 1);
      ctx.lineTo(targetPt.x, targetPt.y + ret);
      ctx.stroke();
      ctx.restore();

      // Missile flight & burst (visually emerges from barrel tip)
      const elapsed = now - shot.startTime;
      const flightT = Math.min(1, Math.max(0, elapsed / shot.flightMs));
      const totalPx = Math.hypot(endPt.x - launchPt.x, endPt.y - launchPt.y);
      const startOffset = Math.min(barrelLen, totalPx * 0.5);
      const startX = launchPt.x + Math.cos(barrelRad) * startOffset;
      const startY = launchPt.y + Math.sin(barrelRad) * startOffset;
      const mx = startX + (endPt.x - startX) * flightT;
      const my = startY + (endPt.y - startY) * flightT;

      // Subtle gradient trail
      const trailGrad = ctx.createLinearGradient(startX, startY, mx, my);
      trailGrad.addColorStop(0, c.accentFade);
      trailGrad.addColorStop(1, shot.isHit ? c.hit : c.accent);
      ctx.strokeStyle = trailGrad;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(startX, startY);
      ctx.lineTo(mx, my);
      ctx.stroke();

      if (flightT < 1) {
        ctx.save();
        ctx.fillStyle = c.accent;
        ctx.beginPath();
        ctx.arc(mx, my, 3.2, 0, Math.PI * 2);
        ctx.fill();
        ctx.restore();
      } else {
        const burstT = Math.min(1, (elapsed - shot.flightMs) / shot.burstMs);
        ctx.save();
        if (shot.isHit) {
          ctx.strokeStyle = c.hit;
          ctx.lineWidth = 2;
          ctx.globalAlpha = 1 - burstT * 0.85;
          ctx.beginPath();
          ctx.arc(endPt.x, endPt.y, 4 + burstT * 14, 0, Math.PI * 2);
          ctx.stroke();
        } else {
          ctx.strokeStyle = c.miss;
          ctx.lineWidth = 2;
          ctx.globalAlpha = 1 - burstT * 0.7;
          const r = 5;
          ctx.beginPath();
          ctx.moveTo(endPt.x - r, endPt.y - r);
          ctx.lineTo(endPt.x + r, endPt.y + r);
          ctx.moveTo(endPt.x + r, endPt.y - r);
          ctx.lineTo(endPt.x - r, endPt.y + r);
          ctx.stroke();
        }
        ctx.restore();
      }

      // Brief muzzle flash ring at barrel tip on launch
      if (elapsed >= 0 && elapsed < 180) {
        const flashT = elapsed / 180;
        ctx.save();
        ctx.strokeStyle = c.gold;
        ctx.lineWidth = 1.4;
        ctx.globalAlpha = (1 - flashT) * 0.75;
        ctx.beginPath();
        ctx.arc(muzzleX, muzzleY, 2.5 + flashT * 6.5, 0, Math.PI * 2);
        ctx.stroke();
        if (elapsed < 90) {
          ctx.fillStyle = c.gold;
          ctx.globalAlpha = 1 - elapsed / 90;
          ctx.beginPath();
          ctx.arc(muzzleX, muzzleY, 2, 0, Math.PI * 2);
          ctx.fill();
        }
        ctx.restore();
      }
    }

    // Launcher structure anchored flush on y = 0 at (90, 0)
    // 1. Rotating tapered barrel + reinforced muzzle collar
    ctx.save();
    ctx.translate(launchPt.x, launchPt.y);
    ctx.rotate(barrelRad);
    ctx.fillStyle = c.subtle;
    ctx.strokeStyle = c.text;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, -2.5);
    ctx.lineTo(barrelLen - 3.5, -1.7);
    ctx.lineTo(barrelLen - 3.5, 1.7);
    ctx.lineTo(0, 2.5);
    ctx.closePath();
    ctx.fill();
    ctx.stroke();

    ctx.fillStyle = c.accent;
    ctx.fillRect(barrelLen - 4, -2.4, 4, 4.8);
    ctx.restore();

    // 2. Turret dome
    ctx.save();
    ctx.fillStyle = c.overlay;
    ctx.strokeStyle = c.subtle;
    ctx.lineWidth = 1.25;
    ctx.beginPath();
    ctx.arc(launchPt.x, launchPt.y - 2, 7.5, Math.PI, 0);
    ctx.closePath();
    ctx.fill();
    ctx.stroke();
    ctx.restore();

    // 3. Trapezoidal base platform resting flush on y = 0
    ctx.save();
    ctx.fillStyle = c.surface;
    ctx.strokeStyle = c.subtle;
    ctx.lineWidth = 1.25;
    ctx.beginPath();
    ctx.moveTo(launchPt.x - 13, launchPt.y);
    ctx.lineTo(launchPt.x - 9, launchPt.y - 4);
    ctx.lineTo(launchPt.x + 9, launchPt.y - 4);
    ctx.lineTo(launchPt.x + 13, launchPt.y);
    ctx.closePath();
    ctx.fill();
    ctx.stroke();
    ctx.restore();

    // 4. Pivot pin at exact (90, 0) origin
    ctx.save();
    ctx.fillStyle = c.accent;
    ctx.beginPath();
    ctx.arc(launchPt.x, launchPt.y, 2.2, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();
  }
}

if (!customElements.get('zero-g-demo')) {
  customElements.define('zero-g-demo', ZeroGDemo);
}
