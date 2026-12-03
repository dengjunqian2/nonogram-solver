// Nonogram solver v4 for make.fun nonogram-solver-01-run-20261202.
// Node 22, standard library only, deterministic (budgets counted in
// search nodes / iterations / moves, never in wall-clock time).
//
// Small and mid-size puzzles (max dim <= 55): exact forward/backward DP
// line solving to a fixed point, probing (single-cell trials), then
// depth-first search; a simulated-annealing guide + guided DFS for the
// mids the plain DFS cannot crack. (Proven: practice 600,000, fresh 700,000.)
//
// Big puzzles (max dim > 55): the SA flow never solves these, so they take
// a different path: heavily damped divide-and-concur (difference map,
// beta 0.1), then an exact coordinate-descent finisher on the row
// projection (closes near-misses in ~10 ms where SA needed 1-4 s). When
// the finisher cost is still low (<= 30), the v3 SA attempts, an exact
// pair-row move, a plain-SA retry from the finisher grid, and one 6000-iter
// D&C restart are tried in turn. Far misses (cost ~300) are left unsolved.
// (v3 proven: practice 900,000, fresh mean 825,000; v4 targets fresh-B i007
// and fresh-D i008, the two measured closable near-misses.)
//
// One program answers a whole set of 10 puzzles in one run: it reads
// /input/<id>/puzzle.txt and writes /output/<id>/solution.txt
// ('#' filled, '.' empty, one line per row).
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

const DEBUG = process.env.NONO_DEBUG === '1';
const COUNT_CAP = 4096; // cap for placement counting (branch heuristic)
const PROBE_LIMIT = 120000; // probing work budget, in line solves, per puzzle

// ---------------------------------------------------------------- line DP
// Scratch buffers, sized for the longest line (70). solveLine is never
// re-entered, so module-level scratch is safe.
const MAXN = 80;
const MAXK = 80;
const _fwd = new Uint8Array((MAXK + 1) * (MAXN + 1));
const _bwd = new Uint8Array((MAXK + 1) * (MAXN + 2));
const _fcnt = new Float64Array((MAXK + 1) * (MAXN + 1));
const _bcnt = new Float64Array((MAXK + 1) * (MAXN + 2));
const _nF = new Int32Array(MAXN + 1);
const _nE = new Int32Array(MAXN + 1);

// Solve one line exactly. `line` is an Int8Array-like of length n with
// values UNKNOWN/FILLED/EMPTY, `clue` an array of block lengths.
// Writes the forced value of every cell into `out` (UNKNOWN where the
// line alone cannot decide) and returns false on contradiction.
function solveLine(line, clue, out, n) {
  const k = clue.length;
  const W1 = n + 1;
  const W2 = n + 2;
  _nF[0] = 0;
  _nE[0] = 0;
  for (let i = 0; i < n; i++) {
    _nF[i + 1] = _nF[i] + (line[i] === FILLED ? 1 : 0);
    _nE[i + 1] = _nE[i] + (line[i] === EMPTY ? 1 : 0);
  }
  const noEmpty = (a, b) => _nE[b] - _nE[a] === 0;
  const noFilled = (a, b) => _nF[b] - _nF[a] === 0;

  // fwd[j*(n+1)+i]: blocks 0..j-1 fit in [0, i).
  // Column 0: only zero blocks fit in an empty prefix.
  for (let j = 0; j <= k; j++) _fwd[j * W1] = j === 0 ? 1 : 0;
  for (let i = 0; i <= n; i++) _fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    const prev = (j - 1) * W1;
    for (let i = 1; i <= n; i++) {
      let ok = 0;
      if (line[i - 1] !== FILLED && _fwd[base + i - 1]) ok = 1;
      const s = i - len;
      if (!ok && s >= 0 && noEmpty(s, i)) {
        if (j === 1) ok = _fwd[s] ? 1 : 0;
        else if (s >= 1 && line[s - 1] !== FILLED && _fwd[prev + s - 1]) ok = 1;
      }
      _fwd[base + i] = ok;
    }
  }
  if (!_fwd[k * W1 + n]) return false;

  // bwd[j*(n+2)+i]: blocks j..k-1 fit in [i, n).
  // Column n: only zero blocks fit in an empty suffix.
  for (let j = 0; j <= k; j++) _bwd[j * W2 + n] = j === k ? 1 : 0;
  for (let i = 0; i <= n; i++) _bwd[k * W2 + i] = noFilled(i, n) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2;
    const next = (j + 1) * W2;
    for (let i = n - 1; i >= 0; i--) {
      let ok = 0;
      if (line[i] !== FILLED && _bwd[base + i + 1]) ok = 1;
      const e = i + len;
      if (!ok && e <= n && noEmpty(i, e)) {
        if (j === k - 1) ok = _bwd[k * W2 + e] ? 1 : 0;
        else if (e < n && line[e] !== FILLED && _bwd[next + e + 1]) ok = 1;
      }
      _bwd[base + i] = ok;
    }
  }

  // For each cell: can it be empty / filled in some consistent placement?
  for (let c = 0; c < n; c++) {
    if (line[c] !== UNKNOWN) {
      out[c] = line[c];
      continue;
    }
    let canEmpty = 0;
    for (let j = 0; j <= k; j++) {
      if (_fwd[j * W1 + c] && _bwd[j * W2 + c + 1]) {
        canEmpty = 1;
        break;
      }
    }
    let canFill = 0;
    for (let j = 0; j < k && !canFill; j++) {
      const len = clue[j];
      for (let s = c - len + 1; s <= c; s++) {
        if (s < 0 || s + len > n) continue;
        if (!noEmpty(s, s + len)) continue;
        const left = j === 0 ? _fwd[s] : s >= 1 && line[s - 1] !== FILLED && _fwd[j * W1 + s - 1];
        if (!left) continue;
        const e = s + len;
        const right = j === k - 1 ? _bwd[k * W2 + e] : e < n && line[e] !== FILLED && _bwd[(j + 1) * W2 + e + 1];
        if (right) {
          canFill = 1;
          break;
        }
      }
    }
    if (!canEmpty && !canFill) return false;
    out[c] = canFill && !canEmpty ? FILLED : !canFill && canEmpty ? EMPTY : UNKNOWN;
  }
  return true;
}

// Count placements of a line (capped) and, for one cell `cell`, how many
// of them fill it. Returns [total, fillCount]. Used only for the branch
// value order, so it may be slower than solveLine.
function lineStats(line, clue, n, cell) {
  const k = clue.length;
  const W1 = n + 1;
  const W2 = n + 2;
  _nF[0] = 0;
  _nE[0] = 0;
  for (let i = 0; i < n; i++) {
    _nF[i + 1] = _nF[i] + (line[i] === FILLED ? 1 : 0);
    _nE[i + 1] = _nE[i] + (line[i] === EMPTY ? 1 : 0);
  }
  const noEmpty = (a, b) => _nE[b] - _nE[a] === 0;
  const noFilled = (a, b) => _nF[b] - _nF[a] === 0;
  const cap = (v) => (v > COUNT_CAP ? COUNT_CAP : v);

  for (let j = 0; j <= k; j++) _fcnt[j * W1] = j === 0 ? 1 : 0;
  for (let i = 0; i <= n; i++) _fcnt[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    const prev = (j - 1) * W1;
    for (let i = 1; i <= n; i++) {
      let v = 0;
      if (line[i - 1] !== FILLED) v += _fcnt[base + i - 1];
      const s = i - len;
      if (s >= 0 && noEmpty(s, i)) {
        if (j === 1) v += _fcnt[s];
        else if (s >= 1 && line[s - 1] !== FILLED) v += _fcnt[prev + s - 1];
      }
      _fcnt[base + i] = cap(v);
    }
  }
  const total = _fcnt[k * W1 + n];
  if (total === 0) return [0, 0];

  for (let j = 0; j <= k; j++) _bcnt[j * W2 + n] = j === k ? 1 : 0;
  for (let i = 0; i <= n; i++) _bcnt[k * W2 + i] = noFilled(i, n) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2;
    const next = (j + 1) * W2;
    for (let i = n - 1; i >= 0; i--) {
      let v = 0;
      if (line[i] !== FILLED) v += _bcnt[base + i + 1];
      const e = i + len;
      if (e <= n && noEmpty(i, e)) {
        if (j === k - 1) v += _bcnt[k * W2 + e];
        else if (e < n && line[e] !== FILLED) v += _bcnt[next + e + 1];
      }
      _bcnt[base + i] = cap(v);
    }
  }
  let fill = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = cell - len + 1; s <= cell; s++) {
      if (s < 0 || s + len > n) continue;
      if (!noEmpty(s, s + len)) continue;
      const left = j === 0 ? _fcnt[s] : s >= 1 && line[s - 1] !== FILLED ? _fcnt[j * W1 + s - 1] : 0;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? _bcnt[k * W2 + e] : e < n && line[e] !== FILLED ? _bcnt[(j + 1) * W2 + e + 1] : 0;
      if (!right) continue;
      fill += left * right;
      if (fill > COUNT_CAP) fill = COUNT_CAP;
    }
  }
  return [total, fill];
}

// ---------------------------------------------------------------- puzzle
function parsePuzzle(text) {
  const lines = text.split('\n');
  const [width, height] = lines[0].trim().split(/\s+/).map(Number);
  const rows = [];
  const cols = [];
  for (let y = 0; y < height; y++) {
    const t = (lines[1 + y] || '0').trim();
    rows.push(t === '0' ? [] : t.split(/\s+/).map(Number));
  }
  for (let x = 0; x < width; x++) {
    const t = (lines[1 + height + x] || '0').trim();
    cols.push(t === '0' ? [] : t.split(/\s+/).map(Number));
  }
  return { width, height, rows, cols };
}

function verify(puzzle, grid) {
  const { width: W, height: H, rows, cols } = puzzle;
  const out = new Int8Array(Math.max(W, H));
  const line = new Int8Array(Math.max(W, H));
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) line[x] = grid[y * W + x];
    if (!solveLine(line, rows[y], out, W)) return false;
    for (let x = 0; x < W; x++) if (out[x] === UNKNOWN) return false;
  }
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) line[y] = grid[y * W + x];
    if (!solveLine(line, cols[x], out, H)) return false;
    for (let y = 0; y < H; y++) if (out[y] === UNKNOWN) return false;
  }
  return true;
}

// Propagate line solving to a fixed point. `grid` is mutated.
// dirtyRows/dirtyCols are arrays of line indices to (re)process first;
// pass null for all lines. `acct` (optional) counts line solves
// against a work limit for probing: {work, limit}.
// Returns 'solved' | 'stuck' | 'contradiction'.
function propagate(puzzle, grid, dirtyRows, dirtyCols, acct) {
  const { width: W, height: H, rows, cols } = puzzle;
  const rowDirty = new Uint8Array(H);
  const colDirty = new Uint8Array(W);
  const queue = [];
  let head = 0;
  const pushRow = (y) => {
    if (!rowDirty[y]) {
      rowDirty[y] = 1;
      queue.push(y);
    }
  };
  const pushCol = (x) => {
    if (!colDirty[x]) {
      colDirty[x] = 1;
      queue.push(H + x);
    }
  };
  if (dirtyRows) for (const y of dirtyRows) pushRow(y);
  else for (let y = 0; y < H; y++) pushRow(y);
  if (dirtyCols) for (const x of dirtyCols) pushCol(x);
  else for (let x = 0; x < W; x++) pushCol(x);

  const line = new Int8Array(Math.max(W, H));
  const out = new Int8Array(Math.max(W, H));
  while (head < queue.length) {
    const id = queue[head++];
    if (id < H) {
      const y = id;
      rowDirty[y] = 0;
      let unknown = 0;
      for (let x = 0; x < W; x++) {
        line[x] = grid[y * W + x];
        if (line[x] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (acct && ++acct.work > acct.limit) return 'stuck';
      if (!solveLine(line, rows[y], out, W)) return 'contradiction';
      for (let x = 0; x < W; x++) {
        if (out[x] !== line[x]) {
          grid[y * W + x] = out[x];
          pushCol(x);
        }
      }
    } else {
      const x = id - H;
      colDirty[x] = 0;
      let unknown = 0;
      for (let y = 0; y < H; y++) {
        line[y] = grid[y * W + x];
        if (line[y] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (acct && ++acct.work > acct.limit) return 'stuck';
      if (!solveLine(line, cols[x], out, H)) return 'contradiction';
      for (let y = 0; y < H; y++) {
        if (out[y] !== line[y]) {
          grid[y * W + x] = out[y];
          pushRow(y);
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
  return verify(puzzle, grid) ? 'solved' : 'contradiction';
}

// First unknown cell of the line with the fewest unknown cells
// (rows scanned first, then columns; ties keep the earliest line).
// Returns {cell, isRow, index} or null when the grid is full.
function pickBranch(puzzle, grid) {
  const { width: W, height: H } = puzzle;
  let bestCell = -1;
  let bestCount = Infinity;
  let bestIsRow = true;
  let bestIndex = -1;
  for (let y = 0; y < H; y++) {
    let n = 0;
    let first = -1;
    for (let x = 0; x < W; x++) {
      if (grid[y * W + x] === UNKNOWN) {
        n++;
        if (first < 0) first = y * W + x;
      }
    }
    if (n > 0 && n < bestCount) {
      bestCount = n;
      bestCell = first;
      bestIsRow = true;
      bestIndex = y;
    }
  }
  for (let x = 0; x < W; x++) {
    let n = 0;
    let first = -1;
    for (let y = 0; y < H; y++) {
      if (grid[y * W + x] === UNKNOWN) {
        n++;
        if (first < 0) first = y * W + x;
      }
    }
    if (n > 0 && n < bestCount) {
      bestCount = n;
      bestCell = first;
      bestIsRow = false;
      bestIndex = x;
    }
  }
  if (bestCell < 0) return null;
  return { cell: bestCell, isRow: bestIsRow, index: bestIndex };
}

// Majority value for a cell on its branch line: FILLED when at least
// half of the line's placements fill it, else EMPTY.
function majorityValue(puzzle, grid, branch) {
  const { width: W, height: H, rows, cols } = puzzle;
  const line = new Int8Array(Math.max(W, H));
  let clue;
  let n;
  let pos;
  if (branch.isRow) {
    const y = branch.index;
    for (let x = 0; x < W; x++) line[x] = grid[y * W + x];
    clue = rows[y];
    n = W;
    pos = branch.cell - y * W;
  } else {
    const x = branch.index;
    for (let y = 0; y < H; y++) line[y] = grid[y * W + x];
    clue = cols[x];
    n = H;
    pos = (branch.cell / W) | 0;
  }
  const [total, fill] = lineStats(line, clue, n, pos);
  if (total === 0) return FILLED;
  return fill * 2 >= total ? FILLED : EMPTY;
}

// Probing: line solving, then each unknown cell tried both ways.
// A value that contradicts is ruled out (the other trial's whole
// propagated grid is adopted); cells both trials agree on are set.
// Repeats until a full pass moves nothing. Work is counted in line
// solves against `limit`, so the phase is deterministic and bounded.
// Mutates `grid`; returns 'solved' | 'stuck' | 'contradiction'.
function probe(puzzle, grid, limit) {
  const { width: W, height: H } = puzzle;
  const acct = { work: 0, limit };
  let st = propagate(puzzle, grid, null, null, acct);
  if (st !== 'stuck' || acct.work > limit) return st;
  for (let moved = true; moved; ) {
    moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      const y = (cell / W) | 0;
      const x = cell % W;
      const gA = grid.slice();
      gA[cell] = FILLED;
      const stA = propagate(puzzle, gA, [y], [x], acct);
      if (stA === 'solved') {
        grid.set(gA);
        return 'solved';
      }
      const gB = grid.slice();
      gB[cell] = EMPTY;
      const stB = propagate(puzzle, gB, [y], [x], acct);
      if (acct.work > limit) return 'stuck';
      if (stB === 'solved' && stA === 'contradiction') {
        grid.set(gB);
        return 'solved';
      }
      if (stA === 'contradiction' && stB === 'contradiction') return 'contradiction';
      let changed = false;
      if (stA === 'contradiction') {
        grid.set(gB);
        changed = true;
      } else if (stB === 'contradiction') {
        grid.set(gA);
        changed = true;
      } else {
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && gA[i] !== UNKNOWN && gA[i] === gB[i]) {
            grid[i] = gA[i];
            changed = true;
          }
        }
        if (changed) {
          const r = propagate(puzzle, grid, null, null, acct);
          if (r !== 'stuck') return r;
          if (acct.work > limit) return 'stuck';
        }
      }
      if (changed) moved = true;
    }
  }
  return 'stuck';
}

// ---------------------------------------------------------------- SA guide
// Simulated annealing over one valid row placement per row (rows always
// satisfy their clue; the cost is the sum over columns of the exact
// minimum flips needed to satisfy the column clue). Deterministic:
// fixed-seed RNG, fixed move budget, no wall-clock use. Only used as a
// fallback for mid-size puzzles the plain DFS cannot solve; the SA best
// grid then guides a second DFS (its values tried first). A guide that
// is far from a solution (cost > SA_GUIDE_COST_MAX) is not trusted.
const SA_MOVES = 80000;
const SA_GUIDE_COST_MAX = 80;
const SA_GUIDE_NODES = 8000;
const SA_MID_MAX_DIM = 55; // only mid-size puzzles (40-50 tier) get the fallback

function mulberry32(a) {
  return function () {
    a |= 0; a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// Min-flip cost of a column arrangement `s` (Uint8Array 0/1) against a
// clue, plus the forward/backward tables flipCost needs.
function saMakeColData(s, clue) {
  const H = s.length, k = clue.length, W2 = k + 1;
  const F = new Float64Array((H + 1) * W2).fill(Infinity);
  const B = new Float64Array((H + 1) * W2).fill(Infinity);
  const prefZero = new Int32Array(H + 1);
  for (let i = 0; i < H; i++) prefZero[i + 1] = prefZero[i] + (s[i] === 0 ? 1 : 0);
  F[0] = 0;
  for (let i = 0; i < H; i++) {
    for (let j = 0; j <= k; j++) {
      const v = F[i * W2 + j];
      if (!Number.isFinite(v)) continue;
      const nv = v + (s[i] ? 1 : 0);
      if (nv < F[(i + 1) * W2 + j]) F[(i + 1) * W2 + j] = nv;
      if (j < k) {
        const L = clue[j];
        if (i + L <= H) {
          const fill = prefZero[i + L] - prefZero[i];
          if (i + L === H) {
            if (v + fill < F[H * W2 + j + 1]) F[H * W2 + j + 1] = v + fill;
          } else {
            const c = v + fill + (s[i + L] ? 1 : 0);
            if (c < F[(i + L + 1) * W2 + j + 1]) F[(i + L + 1) * W2 + j + 1] = c;
          }
        }
      }
    }
  }
  for (let j = 0; j <= k; j++) B[H * W2 + j] = j === k ? 0 : Infinity;
  for (let i = H - 1; i >= 0; i--) {
    for (let j = 0; j <= k; j++) {
      let best = B[(i + 1) * W2 + j] + (s[i] ? 1 : 0);
      if (j < k) {
        const L = clue[j];
        if (i + L <= H) {
          const fill = prefZero[i + L] - prefZero[i];
          let c;
          if (i + L === H) c = fill + B[H * W2 + j + 1];
          else c = fill + (s[i + L] ? 1 : 0) + B[(i + L + 1) * W2 + j + 1];
          if (c < best) best = c;
        }
      }
      B[i * W2 + j] = best;
    }
  }
  return { s, clue, H, k, W2, F, B, prefZero, cost: F[H * W2 + k] };
}

// Exact min-flip cost of a column if cell y were flipped. Verified
// against brute force (0/3000 wrong after fixing the gap/block cases).
function saFlipCost(cd, y) {
  const { s, clue, H, k, W2, F, B, prefZero } = cd;
  const newVal = s[y] ? 0 : 1;
  let best = Infinity;
  for (let j = 0; j <= k; j++) {
    let pre = F[y * W2 + j];
    if (j > 0) {
      const L = clue[j - 1], a = y - L;
      if (a >= 0) {
        const fa = F[a * W2 + j - 1];
        if (Number.isFinite(fa)) {
          const c = fa + (prefZero[y] - prefZero[a]);
          if (c < pre) pre = c;
        }
      }
    }
    const b = B[(y + 1) * W2 + j];
    if (Number.isFinite(pre) && Number.isFinite(b) && pre + newVal + b < best) best = pre + newVal + b;
  }
  const adj = s[y] === 1 ? 1 : -1;
  for (let j = 0; j < k; j++) {
    const L = clue[j];
    const aMin = Math.max(0, y - L + 1), aMax = Math.min(y, H - L);
    for (let a = aMin; a <= aMax; a++) {
      const b = a + L;
      const fa = F[a * W2 + j];
      if (!Number.isFinite(fa)) continue;
      const fill = prefZero[b] - prefZero[a] + adj;
      let c;
      if (b === H) c = fa + fill + B[H * W2 + j + 1];
      else c = fa + fill + (s[b] ? 1 : 0) + B[(b + 1) * W2 + j + 1];
      if (c < best) best = c;
    }
  }
  return best;
}

function saBlockW(wF, a, b) {
  let w = 1;
  for (let t = a; t < b; t++) { w *= wF[t]; if (w === 0) return 0; }
  return w;
}

// Weighted placement sampling. wF[t]/wE[t] = weight of filled/empty at
// t (0 = forbidden). Returns a Uint8Array (0/1) or null.
function saSamplePlacementW(clue, W, wF, wE, rng) {
  const k = clue.length;
  const W1 = W + 1;
  const fwd = new Float64Array((k + 1) * W1);
  fwd[0] = 1;
  for (let i = 0; i <= W; i++) {
    for (let j = 0; j <= k; j++) {
      const v = fwd[j * W1 + i];
      if (v === 0) continue;
      if (i < W && wE[i] > 0) fwd[j * W1 + i + 1] += v * wE[i];
      if (j < k) {
        const L = clue[j];
        if (i + L <= W) {
          let w = 1;
          for (let t = i; t < i + L; t++) { w *= wF[t]; if (w === 0) break; }
          if (w > 0) {
            if (i + L === W) fwd[(j + 1) * W1 + W] += v * w;
            else if (wE[i + L] > 0) fwd[(j + 1) * W1 + i + L + 1] += v * w * wE[i + L];
          }
        }
      }
    }
  }
  const out = new Uint8Array(W);
  let i = W, j = k;
  while (i > 0 || j > 0) {
    let wEmpty = 0, wBlock = 0, a = -1;
    if (i > 0 && wE[i - 1] > 0) wEmpty = fwd[j * W1 + i - 1] * wE[i - 1];
    if (j > 0) {
      const L = clue[j - 1];
      if (i === W && i - L >= 0) { a = i - L; wBlock = fwd[(j - 1) * W1 + a] * saBlockW(wF, a, i); }
      else if (i < W && i - L - 1 >= 0) { a = i - L - 1; wBlock = fwd[(j - 1) * W1 + a] * saBlockW(wF, a, a + L) * wE[i - 1]; }
    }
    const tot = wEmpty + wBlock;
    if (tot === 0) return null;
    if (rng() * tot < wEmpty) i -= 1;
    else {
      const L = clue[j - 1];
      for (let t = a; t < a + L; t++) out[t] = 1;
      i = a; j -= 1;
    }
  }
  return out;
}

function saBlocksOf(row) {
  const out = [];
  for (let i = 0; i < row.length;) {
    if (row[i] === 1) { let j = i; while (j < row.length && row[j] === 1) j++; out.push([i, j]); i = j; }
    else i++;
  }
  return out;
}

// Run the annealing and return {guide, cost} where guide is a flat
// Int8Array in main.ts values (FILLED/EMPTY) and cost is the best
// column min-flip total. Returns null only if no placement exists.
function saGuide(puzzle) {
  const { width: W, height: H, rows, cols } = puzzle;
  const rng = mulberry32(12345);
  const T0 = 2, T1 = 0.02;
  const wOne = new Float64Array(W).fill(1);
  const grid = [];
  for (let y = 0; y < H; y++) {
    const r = saSamplePlacementW(rows[y], W, wOne, wOne, rng);
    if (!r) return null;
    grid.push(r);
  }
  const colData = [];
  let totalCost = 0;
  for (let x = 0; x < W; x++) {
    const s = new Uint8Array(H);
    for (let y = 0; y < H; y++) s[y] = grid[y][x];
    const cd = saMakeColData(s, cols[x]);
    colData.push(cd);
    totalCost += cd.cost;
  }
  let best = totalCost, bestAt = 0, sinceBest = 0;
  let bestGrid = grid.map(r => r.slice());
  const wF = new Float64Array(W), wE = new Float64Array(W);
  for (let m = 0; m < SA_MOVES; m++) {
    const mc = m % 100000;
    const T = T0 * Math.pow(T1 / T0, mc / 100000);
    let y, newRow, changed;
    const r = rng();
    if (r < 0.75) {
      let x = -1;
      for (let t = 0; t < 8; t++) { const cx = (rng() * W) | 0; if (colData[cx].cost > 0) { x = cx; break; } }
      if (x < 0) {
        let any = false;
        for (let cx = 0; cx < W; cx++) if (colData[cx].cost > 0) { x = cx; any = true; break; }
        if (!any) break; // solved (cost 0)
      }
      const cd = colData[x];
      let bestY = -1, bestC = Infinity;
      const off = (rng() * H) | 0;
      for (let t = 0; t < H; t++) {
        const yy = (off + t) % H;
        const c = saFlipCost(cd, yy);
        if (c < bestC) { bestC = c; bestY = yy; }
      }
      y = bestY;
      const desired = cd.s[y] ? 0 : 1;
      for (let t = 0; t < W; t++) { wF[t] = grid[y][t] === 1 ? 4 : 1; wE[t] = grid[y][t] === 0 ? 4 : 1; }
      if (desired === 1) wE[x] = 0; else wF[x] = 0;
      newRow = saSamplePlacementW(rows[y], W, wF, wE, rng);
      if (!newRow) continue;
      changed = [];
      for (let t = 0; t < W; t++) if (newRow[t] !== grid[y][t]) changed.push(t);
      if (changed.length === 0) continue;
    } else if (r < 0.9) {
      y = (rng() * H) | 0;
      const bl = saBlocksOf(grid[y]);
      if (bl.length === 0) continue;
      const bi = (rng() * bl.length) | 0;
      const [a, b] = bl[bi];
      const dir = rng() < 0.5 ? -1 : 1;
      let ok = false;
      if (dir === 1 && b < W && grid[y][b] === 0 && (b + 1 >= W || grid[y][b + 1] === 0)) ok = true;
      if (dir === -1 && a > 0 && grid[y][a - 1] === 0 && (a - 2 < 0 || grid[y][a - 2] === 0)) ok = true;
      if (!ok) continue;
      newRow = grid[y].slice();
      if (dir === 1) { newRow[a] = 0; newRow[b] = 1; changed = [a, b]; }
      else { newRow[b - 1] = 0; newRow[a - 1] = 1; changed = [b - 1, a - 1]; }
    } else {
      y = (rng() * H) | 0;
      newRow = saSamplePlacementW(rows[y], W, wOne, wOne, rng);
      changed = [];
      for (let t = 0; t < W; t++) if (newRow[t] !== grid[y][t]) changed.push(t);
      if (changed.length === 0) continue;
    }
    let delta = 0;
    for (const x of changed) delta += saFlipCost(colData[x], y) - colData[x].cost;
    if (delta <= 0 || rng() < Math.exp(-delta / T)) {
      for (const x of changed) {
        const s = colData[x].s;
        s[y] = newRow[x];
        colData[x] = saMakeColData(s, cols[x]);
      }
      grid[y] = newRow;
      totalCost += delta;
      if (totalCost < best) { best = totalCost; bestAt = m; sinceBest = 0; bestGrid = grid.map(r => r.slice()); }
    }
    sinceBest++;
    if (totalCost === 0) break;
    if (sinceBest > 40000) {
      for (let rr = 0; rr < 5; rr++) {
        const yy = (rng() * H) | 0;
        const nr = saSamplePlacementW(rows[yy], W, wOne, wOne, rng);
        for (let x = 0; x < W; x++) if (nr[x] !== grid[yy][x]) colData[x].s[yy] = nr[x];
        grid[yy] = nr;
      }
      totalCost = 0;
      for (let x = 0; x < W; x++) { colData[x] = saMakeColData(colData[x].s, cols[x]); totalCost += colData[x].cost; }
      sinceBest = 0;
    }
  }
  const guide = new Int8Array(W * H);
  for (let yy = 0; yy < H; yy++) for (let xx = 0; xx < W; xx++) guide[yy * W + xx] = bestGrid[yy][xx] === 1 ? FILLED : EMPTY;
  return { guide, cost: best };
}

// ---------------------------------------------------------------- search
function solvePuzzleSA(puzzle) {
  const { width: W, height: H } = puzzle;
  const cells = W * H;
  const cap = Math.min(600 + 2 * cells, 2000);
  const state = { nodes: 0, cap, best: null, bestKnown: -1, budgetOut: false, probed: 0 };
  // Optional SA guide grid (flat, FILLED/EMPTY); when set, the DFS
  // tries the guide's value first at every branch.
  let guide = null;

  function noteBest(grid) {
    let known = 0;
    for (let i = 0; i < grid.length; i++) if (grid[i] !== UNKNOWN) known++;
    if (known > state.bestKnown) {
      state.bestKnown = known;
      state.best = grid.slice();
    }
  }

  function dfs(grid, first) {
    const st = propagate(puzzle, grid, first ? null : null, null);
    // Note: after a branch guess only the guess's row/col are dirty,
    // but propagate() re-queues all lines on the first call only via
    // the null arguments; see dfsGuess below for the incremental path.
    if (st === 'solved') return grid;
    if (st === 'contradiction') return null;
    noteBest(grid);
    if (state.nodes >= state.cap) {
      state.budgetOut = true;
      return null;
    }
    const branch = pickBranch(puzzle, grid);
    if (!branch) return null;
    const firstVal = guide ? guide[branch.cell] : majorityValue(puzzle, grid, branch);
    const order = firstVal === FILLED ? [FILLED, EMPTY] : [EMPTY, FILLED];
    state.nodes++;
    for (const v of order) {
      const g2 = grid.slice();
      g2[branch.cell] = v;
      const r = dfsGuess(g2, branch);
      if (r) return r;
      if (state.budgetOut) return null;
    }
    return null;
  }

  // Same as dfs, but seeds propagation with only the guessed cell's
  // row and column dirty, so the work queue stays incremental.
  function dfsGuess(grid, branch) {
    const y = (branch.cell / W) | 0;
    const x = branch.cell % W;
    const st = propagate(puzzle, grid, [y], [x]);
    if (st === 'solved') return grid;
    if (st === 'contradiction') return null;
    noteBest(grid);
    if (state.nodes >= state.cap) {
      state.budgetOut = true;
      return null;
    }
    const b2 = pickBranch(puzzle, grid);
    if (!b2) return null;
    const firstVal = guide ? guide[b2.cell] : majorityValue(puzzle, grid, b2);
    const order = firstVal === FILLED ? [FILLED, EMPTY] : [EMPTY, FILLED];
    state.nodes++;
    for (const v of order) {
      const g2 = grid.slice();
      g2[b2.cell] = v;
      const r = dfsGuess(g2, b2);
      if (r) return r;
      if (state.budgetOut) return null;
    }
    return null;
  }

  const grid = new Int8Array(cells);
  // Phase 1: propagation, then probing (single-cell trials). Probing
  // is what cracks the mid-size puzzles: it forces nearly every cell
  // of i005/i006, leaving a trivial search behind.
  const st0 = propagate(puzzle, grid, null, null, null);
  if (st0 === 'solved') {
    return { grid, solved: true, nodes: 0, cap, budgetOut: false, probed: 0 };
  }
  if (st0 !== 'contradiction') {
    const stP = probe(puzzle, grid, PROBE_LIMIT);
    if (stP === 'solved') {
      return { grid, solved: true, nodes: 0, cap, budgetOut: false, probed: 1 };
    }
    if (stP === 'contradiction') {
      return { grid, solved: false, nodes: 0, cap, budgetOut: false, probed: 1 };
    }
    state.probed = 1;
    noteBest(grid);
  }
  // Keep the post-probe grid: the plain DFS mutates `grid`, and the
  // guided fallback below restarts from here.
  const postProbe = grid.slice();
  // Phase 2: depth-first search on what is left.
  const solved = dfs(grid, true);
  if (solved) {
    return { grid: solved, solved: true, nodes: state.nodes, cap, budgetOut: false, probed: state.probed };
  }
  // Phase 3 (fallback, mid-size puzzles only): run the annealing to get
  // a near-solution grid, then re-run the DFS guided by it. The plain
  // DFS cannot crack the hard mid-size puzzles even at 20,000 nodes,
  // but the guided DFS solves them (verified: fresh 45x42 i006, plain
  // DFS 20,000 nodes / 92% known / unsolved -> guided 6,706 nodes /
  // solved). Big puzzles (60-70) are skipped: the SA cannot get close
  // there (cost ~175) and the guide does not help.
  if (Math.max(W, H) <= SA_MID_MAX_DIM) {
    const sa = saGuide(puzzle);
    if (sa && sa.cost <= SA_GUIDE_COST_MAX) {
      const plainBest = state.best;
      const plainBestKnown = state.bestKnown;
      const plainNodes = state.nodes;
      state.nodes = 0;
      state.cap = SA_GUIDE_NODES;
      state.budgetOut = false;
      state.best = null;
      state.bestKnown = -1;
      guide = sa.guide;
      const g2 = postProbe.slice();
      const solved2 = dfs(g2, true);
      guide = null;
      if (solved2) {
        return { grid: solved2, solved: true, nodes: plainNodes + state.nodes, cap, budgetOut: false, probed: state.probed };
      }
      let finalBest = plainBest;
      let finalKnown = plainBestKnown;
      if (state.best && state.bestKnown > finalKnown) {
        finalBest = state.best;
        finalKnown = state.bestKnown;
      }
      return { grid: finalBest || postProbe, solved: false, nodes: plainNodes + state.nodes, cap, budgetOut: state.budgetOut, probed: state.probed };
    }
  }
  const finalGrid = state.best || grid;
  return { grid: finalGrid, solved: false, nodes: state.nodes, cap, budgetOut: state.budgetOut, probed: state.probed };
}

// ---------------------------------------------------------------- divide-and-concur (D&C)
// Exact line solving + difference-map projections, used by the big-puzzle path.
function lineMatches(grid, off, stride, len, clue) {
  let run = 0;
  let bi = 0;
  for (let i = 0; i < len; i++) {
    if (grid[off + i * stride] === FILLED) {
      run++;
    } else if (run > 0) {
      if (bi >= clue.length || clue[bi] !== run) return false;
      bi++;
      run = 0;
    }
  }
  if (run > 0) {
    if (bi >= clue.length || clue[bi] !== run) return false;
    bi++;
  }
  return bi === clue.length;
}

function countBadRows(puz, grid) {
  const { W, H, rows } = puz;
  let bad = 0;
  for (let y = 0; y < H; y++) if (!lineMatches(grid, y * W, 1, W, rows[y])) bad++;
  return bad;
}

function countBadCols(puz, grid) {
  const { W, H, cols } = puz;
  let bad = 0;
  for (let x = 0; x < W; x++) if (!lineMatches(grid, x, W, H, cols[x])) bad++;
  return bad;
}

function verifyGrid(puz, grid) {
  return countBadRows(puz, grid) === 0 && countBadCols(puz, grid) === 0;
}

// ---------- scratch buffers ----------

function makeScratch(Lmax, Kmax) {
  return {
    noE: new Int32Array(Lmax + 1),
    noF: new Int32Array(Lmax + 1),
    fwd: new Uint8Array((Kmax + 1) * (Lmax + 1)),
    bwd: new Uint8Array((Kmax + 1) * (Lmax + 1)),
    canEmpty: new Uint8Array(Lmax),
    fillMark: new Int32Array(Lmax + 1),
  };
}

function makePscratch(Lmax, Kmax) {
  return {
    PE: new Float64Array(Lmax + 1),
    PF: new Float64Array(Lmax + 1),
    f: new Float64Array((Kmax + 1) * (Lmax + 1)),
    pref: new Int32Array(Kmax + 1),
  };
}


// ---------- exact line solving ----------

// Force every cell a single line settles on its own.
// `line`: Int8Array of UNKNOWN/FILLED/EMPTY; `clue`: block lengths;
// `out`: Int8Array, receives the line with forced cells written in.
// Returns false on contradiction, else true.
function forceLine(line, clue, out, sc) {
  const L = line.length;
  const k = clue.length;
  const W1 = L + 1;
  const { noE, noF, fwd, bwd, canEmpty, fillMark } = sc;
  noE[0] = 0;
  noF[0] = 0;
  for (let i = 0; i < L; i++) {
    noE[i + 1] = noE[i] + (line[i] === FILLED ? 1 : 0);
    noF[i + 1] = noF[i] + (line[i] === EMPTY ? 1 : 0);
  }
  // canBeEmpty(a, b): cells [a, b) hold no FILLED; canBeFilled(a, b): no EMPTY.
  const canBeEmpty = (a, b) => noE[b] - noE[a] === 0;
  const canBeFilled = (a, b) => noF[b] - noF[a] === 0;
  // fwd[j][i]: the first j blocks fit in the first i cells.
  for (let i = 0; i <= L; i++) fwd[i] = canBeEmpty(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    const prev = (j - 1) * W1;
    fwd[base] = 0;
    for (let i = 1; i <= L; i++) {
      let ok = 0;
      if (line[i - 1] !== FILLED && fwd[base + i - 1]) {
        ok = 1;
      } else {
        const s = i - len;
        if (s >= 0 && canBeFilled(s, i)) {
          if (s === 0) {
            if (fwd[prev]) ok = 1;
          } else if (line[s - 1] !== FILLED && fwd[prev + s - 1]) {
            ok = 1;
          }
        }
      }
      fwd[base + i] = ok;
    }
  }
  if (!fwd[k * W1 + L]) return false;
  // bwd[j][i]: blocks j..k-1 fit in [i, L).
  for (let i = 0; i <= L; i++) bwd[k * W1 + i] = canBeEmpty(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W1;
    const next = (j + 1) * W1;
    bwd[base + L] = 0;
    for (let i = L - 1; i >= 0; i--) {
      let ok = 0;
      if (line[i] !== FILLED && bwd[base + i + 1]) {
        ok = 1;
      } else {
        const e = i + len;
        if (e <= L && canBeFilled(i, e)) {
          if (e === L) {
            if (j + 1 === k) ok = 1;
          } else if (line[e] !== FILLED && bwd[next + e + 1]) {
            ok = 1;
          }
        }
      }
      bwd[base + i] = ok;
    }
  }
  // A cell can be empty when some split of the blocks leaves it out.
  for (let c = 0; c < L; c++) {
    let e = 0;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] && bwd[j * W1 + c + 1]) {
        e = 1;
        break;
      }
    }
    canEmpty[c] = e;
  }
  // A cell can be filled when some feasible block placement covers it.
  fillMark.fill(0);
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    const prev = j * W1;
    const next = (j + 1) * W1;
    for (let s = 0; s + len <= L; s++) {
      if (!canBeFilled(s, s + len)) continue;
      const e = s + len;
      let left = 0;
      if (s === 0) {
        left = j === 0 ? 1 : 0;
      } else if (line[s - 1] !== FILLED && fwd[prev + s - 1]) {
        left = 1;
      }
      if (!left) continue;
      let right = 0;
      if (e === L) {
        right = j + 1 === k ? 1 : 0;
      } else if (line[e] !== FILLED && bwd[next + e + 1]) {
        right = 1;
      }
      if (!right) continue;
      fillMark[s]++;
      fillMark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c];
    const f = run > 0;
    const e = canEmpty[c] === 1;
    if (!f && !e) return false;
    if (line[c] === UNKNOWN) out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
    else out[c] = line[c];
  }
  return true;
}

// Line solving to a fixed point on `grid` (changed in place).
// dirtyR/dirtyC mark the lines to solve first; null means all of them.
// Returns 'solved' | 'stuck' | 'contradiction'.
function lineSolve(puz, grid, sc, dirtyR, dirtyC) {
  const { W, H, rows, cols } = puz;
  const rowBuf = new Int8Array(W);
  const rowOut = new Int8Array(W);
  const colBuf = new Int8Array(H);
  const colOut = new Int8Array(H);
  const rD = dirtyR ?? new Uint8Array(H).fill(1);
  const cD = dirtyC ?? new Uint8Array(W).fill(1);
  for (let more = true; more; ) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rD[y]) continue;
      rD[y] = 0;
      let unk = 0;
      for (let x = 0; x < W; x++) {
        rowBuf[x] = grid[y * W + x];
        if (rowBuf[x] === UNKNOWN) unk++;
      }
      if (unk === 0) continue;
      if (!forceLine(rowBuf, rows[y], rowOut, sc)) return 'contradiction';
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x]) {
          grid[y * W + x] = rowOut[x];
          cD[x] = 1;
          more = true;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!cD[x]) continue;
      cD[x] = 0;
      let unk = 0;
      for (let y = 0; y < H; y++) {
        colBuf[y] = grid[y * W + x];
        if (colBuf[y] === UNKNOWN) unk++;
      }
      if (unk === 0) continue;
      if (!forceLine(colBuf, cols[x], colOut, sc)) return 'contradiction';
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y]) {
          grid[y * W + x] = colOut[y];
          rD[y] = 1;
          more = true;
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
  return verifyGrid(puz, grid) ? 'solved' : 'contradiction';
}

function projectLine(vals, clue, out, ps) {
  const L = vals.length;
  const k = clue.length;
  const W1 = L + 1;
  const { PE, PF, f } = ps;
  PE[0] = 0;
  PF[0] = 0;
  for (let i = 0; i < L; i++) {
    const v = vals[i];
    PE[i + 1] = PE[i] + v * v;
    const d = 1 - v;
    PF[i + 1] = PF[i] + d * d;
  }
  // pref[j] = total length of the first j blocks.
  const pref = ps.pref;
  pref[0] = 0;
  for (let j = 0; j < k; j++) pref[j + 1] = pref[j] + clue[j];
  const totalLen = pref[k];
  const INF = Infinity;
  for (let i = 0; i <= L; i++) f[i] = PE[i];
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    const prev = (j - 1) * W1;
    // First j blocks need pref[j] + (j - 1) cells; the remaining k - j
    // blocks need (totalLen - pref[j]) + (k - j - 1) cells after i.
    const lo = pref[j] + (j - 1);
    const hi = L - (totalLen - pref[j]) - Math.max(0, k - j - 1);
    for (let i = 0; i <= L; i++) f[base + i] = INF;
    for (let i = Math.max(1, lo); i <= hi; i++) {
      const v = vals[i - 1];
      let best = f[base + i - 1] + v * v;
      const s = i - len;
      if (s >= 0) {
        let c;
        if (s === 0) {
          c = f[prev];
        } else {
          const sv = vals[s - 1];
          c = f[prev + s - 1] + sv * sv;
        }
        c += PF[i] - PF[s];
        if (c < best) best = c;
      }
      f[base + i] = best;
    }
  }
  let j = k;
  let i = L;
  while (i > 0) {
    if (j === 0) {
      out[i - 1] = 0;
      i--;
      continue;
    }
    const base = j * W1;
    const v = vals[i - 1];
    if (f[base + i] === f[base + i - 1] + v * v) {
      out[i - 1] = 0;
      i--;
      continue;
    }
    const len = clue[j - 1];
    const s = i - len;
    for (let c = s; c < i; c++) out[c] = 1;
    if (s > 0) out[s - 1] = 0;
    j--;
    i = s - 1;
  }
  return f[k * W1 + L];
}

// Project every row of the soft grid `src` onto its row clue, into `dst`.
// Returns the total projection cost (sum of the lines' minimum costs).
function projectRows(puz, src, dst, ps) {
  const { W, H, rows } = puz;
  const vals = new Float64Array(W);
  const out = new Float64Array(W);
  let total = 0;
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) vals[x] = src[y * W + x];
    total += projectLine(vals, rows[y], out, ps);
    for (let x = 0; x < W; x++) dst[y * W + x] = out[x];
  }
  return total;
}

// Project every column of the soft grid `src` onto its column clue, into `dst`.
// Returns the total projection cost.
function projectCols(puz, src, dst, ps) {
  const { W, H, cols } = puz;
  const vals = new Float64Array(H);
  const out = new Float64Array(H);
  let total = 0;
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) vals[y] = src[y * W + x];
    total += projectLine(vals, cols[x], out, ps);
    for (let y = 0; y < H; y++) dst[y * W + x] = out[y];
  }
  return total;
}

// Difference map: x <- x + beta * (P_rows(2 P_cols(x) - x) - P_cols(x)).
// `trace` (optional array) receives {it, badY, badW, d, cost} every 50 iterations.
// `opts`: { beta = 1, spread = 0.2, clamp = 0 } — the init jitter half-width
// for unknown cells, and an optional clamp of x into [-clamp, 1 + clamp]
// after each update (0 = no clamp).
function dcSolve(puz, grid, ps, iters, restarts, trace, opts) {
  const beta = opts?.beta ?? 1;
  const spread = opts?.spread ?? 0.2;
  const clamp = opts?.clamp ?? 0;
  const { W, H } = puz;
  const N = W * H;
  const x = new Float64Array(N);
  const y = new Float64Array(N);
  const w = new Float64Array(N);
  const z = new Float64Array(N);
  for (let restart = 0; restart < restarts; restart++) {
    const rng = mulberry32(
      (W * 73856093) ^ (H * 19349663) ^ ((restart + 1) * 83492791),
    );
    for (let i = 0; i < N; i++) {
      const g = grid[i];
      x[i] = g === FILLED ? 1 : g === EMPTY ? 0 : 0.5 + (rng() - 0.5) * spread;
    }
    for (let it = 0; it < iters; it++) {
      projectCols(puz, x, y, ps);
      const badY = countBadRows(puz, y);
      if (badY === 0) return { solved: true, grid: y, restart, it };
      for (let i = 0; i < N; i++) z[i] = 2 * y[i] - x[i];
      const cost = projectRows(puz, z, w, ps);
      const badW = countBadCols(puz, w);
      if (badW === 0) return { solved: true, grid: w, restart, it };
      if (trace && it % 50 === 0) {
        let d = 0;
        for (let i = 0; i < N; i++) if (y[i] !== w[i]) d++;
        trace.push({ restart, it, badY, badW, d, cost: Math.round(cost) });
      }
      for (let i = 0; i < N; i++) x[i] += beta * (w[i] - y[i]);
      if (clamp > 0) {
        for (let i = 0; i < N; i++) {
          if (x[i] < -clamp) x[i] = -clamp;
          else if (x[i] > 1 + clamp) x[i] = 1 + clamp;
        }
      }
    }
  }
  return { solved: false, soft: x, colProj: y, rowProj: w };
}

// ---------------------------------------------------------------- v4: exact finishers
// v4 adds two exact, deterministic finishers for the big-puzzle path, plus
// a fix for a real bug in v3MinFlip (see below).
//
// 1. Coordinate descent (bestRowPlacement + v4CoordDescent): given a grid
// whose rows are all valid placements, each row is replaced by the exact
// placement minimizing the total column min-flip cost (a per-row DP over
// the column costs, which are exact via saFlipCost). Sweeps repeat until
// no row improves or cost hits 0. This closes Type-A near-misses (cost
// ~6) in ~10 ms, where the SA attempts needed 1-4 s and sometimes failed.
// Verified: bestRowPlacement matches brute force on 3000 random trials.
//
// 2. Pair-row joint best response (v4PairBestResponse): the exact joint
// optimum of two rows at once (a product DP over both rows' block states),
// for local optima no single-row move can leave. Verified against brute
// force on 400 random trials.
//
// 3. v3MinFlip BUG FIX: when a block starts at position 0 (s0 === 0) the
// old code used base = 0, i.e. it placed the earlier blocks for free.
// The correct base is prev[0] (0 only when no earlier block exists, INF
// otherwise). The old code underestimated the column min-flip cost, so
// the wCost gate admitted puzzles it should not have. v3MinFlip is only
// used for the gate, so no solved puzzle is affected.

// Exact best-response for one row: given per-column costs of this cell
// being 0 (cost0[x]) or 1 (cost1[x]), find the valid placement of the row
// clue minimizing the sum of chosen costs. `forced` (optional Int8Array
// with -1 = free, 0/1 = cell forced) forbids placements that disagree.
// Returns {placement, total}.
function v4BestRowPlacement(cost0, cost1, clue, W, forced) {
  const k = clue.length;
  const INF = 1e9;
  const W1 = W + 1;
  const dp = new Float64Array((k + 1) * W1).fill(INF);
  const ch = new Int8Array((k + 1) * W1).fill(0);
  const pref0 = new Float64Array(W1);
  for (let i = 0; i < W; i++) pref0[i + 1] = pref0[i] + (forced && forced[i] === 1 ? INF : cost0[i]);
  dp[0] = 0;
  for (let i = 1; i <= W; i++) dp[i] = pref0[i];
  for (let j = 1; j <= k; j++) {
    const L = clue[j - 1];
    const row = j * W1;
    const prev = (j - 1) * W1;
    for (let i = 1; i <= W; i++) {
      let best = dp[row + i - 1] + (forced && forced[i - 1] === 1 ? INF : cost0[i - 1]);
      let isBlock = 0;
      if (i >= L) {
        let base, sep = 0;
        if (i - L === 0) base = dp[prev];
        else if (i - L - 1 >= 0) { base = dp[prev + i - L - 1]; sep = (forced && forced[i - L - 1] === 1 ? INF : cost0[i - L - 1]); }
        else base = INF;
        if (Number.isFinite(base) && base < INF) {
          let fill = 0, ok = true;
          for (let t = i - L; t < i; t++) {
            if (forced && forced[t] === 0) { ok = false; break; }
            fill += cost1[t];
          }
          if (ok) {
            const c = base + sep + fill;
            if (c < best) { best = c; isBlock = 1; }
          }
        }
      }
      dp[row + i] = best;
      ch[row + i] = isBlock;
    }
  }
  const total = dp[k * W1 + W];
  const placement = new Uint8Array(W);
  let i = W, j = k;
  while (i > 0) {
    if (j > 0 && ch[j * W1 + i] === 1) {
      const L = clue[j - 1];
      for (let t = i - L; t < i; t++) placement[t] = 1;
      i -= L;
      if (i > 0) i -= 1;
      j -= 1;
    } else {
      i -= 1;
    }
  }
  return { placement, total };
}

// Coordinate descent over rows. grid is an array of Uint8Array rows (0/1);
// every row must already be a valid placement (unless forced cells are
// given, in which case the first sweep repairs rows to respect them).
// `forcedRows` (optional): array indexed by y of Int8Array(W), -1 = free,
// 0/1 = cell forced. Mutates grid in place. Returns {cost, sweeps}.
function v4CoordDescent(puzzle, grid, maxSweeps, forcedRows) {
  const { width: W, height: H, rows, cols } = puzzle;
  const colData = [];
  let total = 0;
  for (let x = 0; x < W; x++) {
    const s = new Uint8Array(H);
    for (let y = 0; y < H; y++) s[y] = grid[y][x];
    const cd = saMakeColData(s, cols[x]);
    colData.push(cd);
    total += cd.cost;
  }
  const c0 = new Float64Array(W), c1 = new Float64Array(W);
  let sweeps = 0;
  for (let sw = 0; sw < (maxSweeps ?? 20); sw++) {
    sweeps = sw + 1;
    let improved = false;
    for (let y = 0; y < H; y++) {
      let curRowCost = 0;
      for (let x = 0; x < W; x++) {
        const cd = colData[x];
        if (grid[y][x] === 1) { c1[x] = cd.cost; c0[x] = saFlipCost(cd, y); curRowCost += c1[x]; }
        else { c0[x] = cd.cost; c1[x] = saFlipCost(cd, y); curRowCost += c0[x]; }
      }
      const forced = forcedRows ? forcedRows[y] : undefined;
      const { placement, total: best } = v4BestRowPlacement(c0, c1, rows[y], W, forced);
      if (!Number.isFinite(best)) continue;
      let violates = false;
      if (forced) {
        for (let x = 0; x < W; x++) if (forced[x] >= 0 && forced[x] !== grid[y][x]) { violates = true; break; }
      }
      if (violates || best < curRowCost - 1e-9) {
        const changed = [];
        for (let x = 0; x < W; x++) if (placement[x] !== grid[y][x]) changed.push(x);
        for (const x of changed) colData[x].s[y] = placement[x];
        grid[y] = placement;
        for (const x of changed) colData[x] = saMakeColData(colData[x].s, cols[x]);
        total += best - curRowCost;
        improved = true;
      }
    }
    if (!improved || total === 0) break;
  }
  let finalCost = 0;
  for (let x = 0; x < W; x++) {
    const s = new Uint8Array(H);
    for (let y = 0; y < H; y++) s[y] = grid[y][x];
    finalCost += saMakeColData(s, cols[x]).cost;
  }
  return { cost: finalCost, sweeps };
}

// Total column min-flip cost of a row-valid grid (exact).
function v4GridCost(puzzle, grid) {
  const { width: W, height: H, cols } = puzzle;
  let total = 0;
  for (let x = 0; x < W; x++) {
    const s = new Uint8Array(H);
    for (let y = 0; y < H; y++) s[y] = grid[y][x];
    total += saMakeColData(s, cols[x]).cost;
  }
  return total;
}

// Convert a v3SaAttempt result (Int8Array FILLED/EMPTY) to Uint8Array rows.
function v4SaGridToRows(r, W, H) {
  const grid = [];
  for (let y = 0; y < H; y++) {
    const row = new Uint8Array(W);
    for (let x = 0; x < W; x++) row[x] = r.grid[y * W + x] === FILLED ? 1 : 0;
    grid.push(row);
  }
  return grid;
}

// Convert Uint8Array rows to the Int8Array FILLED/EMPTY grid main.ts uses.
function v4RowsToGrid(rows, W, H) {
  const grid = new Int8Array(W * H);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) grid[y * W + x] = rows[y][x] === 1 ? FILLED : EMPTY;
  return grid;
}

// Pair-row joint best response: the exact joint optimum of rows y1 and y2
// (a product DP over both rows' block states), minimizing the total column
// min-flip cost. Returns {p1, p2, total} or null. Does not mutate grid.
function v4PairBestResponse(puzzle, grid, y1, y2) {
  const { width: W, height: H, rows, cols } = puzzle;
  const clue1 = rows[y1], clue2 = rows[y2];
  const k1 = clue1.length, k2 = clue2.length;
  const m1 = k1 ? Math.max(...clue1) : 0;
  const m2 = k2 ? Math.max(...clue2) : 0;
  const S1 = (k1 + 1) * (m1 + 1), S2 = (k2 + 1) * (m2 + 1);
  const nS = S1 * S2;
  const sid = (j1, r1, j2, r2) => ((j1 * (m1 + 1) + r1) * S2 + j2 * (m2 + 1) + r2);
  const g00 = new Float64Array(W), g01 = new Float64Array(W);
  const g10 = new Float64Array(W), g11 = new Float64Array(W);
  for (let x = 0; x < W; x++) {
    const s = new Uint8Array(H);
    for (let y = 0; y < H; y++) s[y] = grid[y][x];
    const cd = saMakeColData(s, cols[x]);
    const a0 = grid[y1][x], b0 = grid[y2][x];
    const both = new Uint8Array(s);
    both[y1] = 1 - a0; both[y2] = 1 - b0;
    const cBoth = saMakeColData(both, cols[x]).cost;
    const cA = saFlipCost(cd, y1), cB = saFlipCost(cd, y2), c0 = cd.cost;
    const tab = (a, b) =>
      a === a0 && b === b0 ? c0 :
      a !== a0 && b === b0 ? cA :
      a === a0 && b !== b0 ? cB : cBoth;
    g00[x] = tab(0, 0); g01[x] = tab(0, 1); g10[x] = tab(1, 0); g11[x] = tab(1, 1);
  }
  const G = [g00, g01, g10, g11];
  function trans(j, r, v, clue) {
    const k = clue.length;
    if (r === 0) {
      if (v === 0) return [j, 0];
      return j < k ? [j, 1] : null;
    }
    if (v === 1) return r < clue[j] ? [j, r + 1] : null;
    return r === clue[j] ? [j + 1, 0] : null;
  }
  function decode(st) {
    const B = st % S2, A = (st / S2) | 0;
    return [(A / (m1 + 1)) | 0, A % (m1 + 1), (B / (m2 + 1)) | 0, B % (m2 + 1)];
  }
  const INF = 1e9;
  const layers = [];
  let prev = new Float64Array(nS).fill(INF);
  prev[sid(0, 0, 0, 0)] = 0;
  layers.push(prev);
  let active = [sid(0, 0, 0, 0)];
  for (let x = 0; x < W; x++) {
    const cur = new Float64Array(nS).fill(INF);
    const nextActive = [];
    const seen = new Uint8Array(nS);
    for (const st of active) {
      const base = prev[st];
      if (!Number.isFinite(base)) continue;
      const [j1, r1, j2, r2] = decode(st);
      for (let a = 0; a <= 1; a++) {
        const t1 = trans(j1, r1, a, clue1);
        if (!t1) continue;
        for (let b = 0; b <= 1; b++) {
          const t2 = trans(j2, r2, b, clue2);
          if (!t2) continue;
          const ns = sid(t1[0], t1[1], t2[0], t2[1]);
          const c = base + G[a * 2 + b][x];
          if (c < cur[ns]) {
            cur[ns] = c;
            if (!seen[ns]) { seen[ns] = 1; nextActive.push(ns); }
          }
        }
      }
    }
    layers.push(cur);
    prev = cur;
    active = nextActive;
    if (active.length === 0) return null;
  }
  let best = INF, bestSt = -1;
  for (const st of active) {
    const [j1, r1, j2, r2] = decode(st);
    const ok1 = (j1 === k1 && r1 === 0) || (k1 > 0 && j1 === k1 - 1 && r1 === clue1[k1 - 1]);
    const ok2 = (j2 === k2 && r2 === 0) || (k2 > 0 && j2 === k2 - 1 && r2 === clue2[k2 - 1]);
    if (ok1 && ok2 && prev[st] < best) { best = prev[st]; bestSt = st; }
  }
  if (bestSt < 0) return null;
  const p1 = new Uint8Array(W), p2 = new Uint8Array(W);
  let st = bestSt;
  for (let x = W; x > 0; x--) {
    const layer = layers[x], prevLayer = layers[x - 1];
    const [j1, r1, j2, r2] = decode(st);
    let found = false;
    for (let a = 0; a <= 1 && !found; a++) {
      for (let b = 0; b <= 1 && !found; b++) {
        for (let pj1 = 0; pj1 <= k1 && !found; pj1++) {
          for (let pr1 = 0; pr1 <= m1 && !found; pr1++) {
            const t1 = trans(pj1, pr1, a, clue1);
            if (!t1 || t1[0] !== j1 || t1[1] !== r1) continue;
            for (let pj2 = 0; pj2 <= k2 && !found; pj2++) {
              for (let pr2 = 0; pr2 <= m2 && !found; pr2++) {
                const t2 = trans(pj2, pr2, b, clue2);
                if (!t2 || t2[0] !== j2 || t2[1] !== r2) continue;
                const pst = sid(pj1, pr1, pj2, pr2);
                if (Math.abs(prevLayer[pst] + G[a * 2 + b][x - 1] - layer[st]) < 1e-9) {
                  p1[x - 1] = a; p2[x - 1] = b;
                  st = pst; found = true;
                }
              }
            }
          }
        }
      }
    }
    if (!found) return null;
  }
  return { p1, p2, total: best };
}

// v4: run a SINGLE D&C restart (index r) for `iters` iterations, mirroring
// dcSolve's loop body exactly (same seed formula, same update). Used for the
// escalation (restart 1 at 6000 iters). Main.ts scope: projectCols,
// projectRows, countBadRows, countBadCols, mulberry32, FILLED, EMPTY.
function v4DcOneRestart(puz, grid, ps, iters, r, beta, spread) {
  const { W, H } = puz;
  const N = W * H;
  const x = new Float64Array(N), y = new Float64Array(N), w = new Float64Array(N), z = new Float64Array(N);
  const rng = mulberry32((W * 73856093) ^ (H * 19349663) ^ ((r + 1) * 83492791));
  for (let i = 0; i < N; i++) {
    const g = grid[i];
    x[i] = g === FILLED ? 1 : g === EMPTY ? 0 : 0.5 + (rng() - 0.5) * spread;
  }
  for (let it = 0; it < iters; it++) {
    projectCols(puz, x, y, ps);
    if (countBadRows(puz, y) === 0) return { solved: true, grid: y };
    for (let i = 0; i < N; i++) z[i] = 2 * y[i] - x[i];
    projectRows(puz, z, w, ps);
    if (countBadCols(puz, w) === 0) return { solved: true, grid: w };
    for (let i = 0; i < N; i++) x[i] += beta * (w[i] - y[i]);
  }
  return { solved: false, rowProj: w };
}

// ---------------------------------------------------------------- v3: big-puzzle path
// Big puzzles (max dim > 55) are cracked by divide-and-concur (difference
// map, beta 0.1) followed, when the row projection is close to a solution,
// by simulated annealing seeded from that projection. The plain SA solver
// never solves these (its SA stalls at cost ~175 from a random start);
// the D&C projections sit at cost ~6 (near-miss) or ~300 (far), and the
// hybrid SA closes the near-misses in ~1-4 s.
const V3_DC_ITERS = 3000;
const V3_DC_RESTARTS = 2;
const V3_SA_COST_MAX = 30; // run the hybrid SA only if w's column cost is this low
const V3_SA_MOVES = 20000;
const V4_NEAR_MAX = 30; // finisher-cost gate for the expensive near-miss attempts
const V4_PAIR_MAX = 6; // pair-DP only when very close
const V4_PAIR_ROWS = 6; // cap on candidate rows for the pair-DP
const V4_ESC_ITERS = 6000; // escalation D&C iterations (one restart only)

// Exact min flips to make binary array s satisfy clue blocks.
function v3MinFlip(s, clue) {
  const L = s.length, k = clue.length;
  const INF = 1e9;
  const prefOn = new Int32Array(L + 1);
  for (let i = 0; i < L; i++) prefOn[i + 1] = prefOn[i] + (s[i] === 1 ? 1 : 0);
  const flipsToOne = (a, b) => (b - a) - (prefOn[b] - prefOn[a]);
  const flipsToZero = (a, b) => prefOn[b] - prefOn[a];
  let prev = new Float64Array(L + 1), cur = new Float64Array(L + 1);
  for (let i = 0; i <= L; i++) prev[i] = flipsToZero(0, i);
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    cur.fill(INF);
    for (let i = 0; i <= L; i++) {
      let best = INF;
      if (i > 0) best = Math.min(best, cur[i - 1] + (s[i - 1] === 1 ? 1 : 0));
      const s0 = i - len;
      if (s0 >= 0) {
        let base;
        if (s0 === 0) base = prev[0]; // v4 fix: was 0 (placed earlier blocks for free)
        else base = prev[s0 - 1] + (s[s0 - 1] === 1 ? 1 : 0);
        best = Math.min(best, base + flipsToOne(s0, i));
      }
      cur[i] = best;
    }
    [prev, cur] = [cur, prev];
  }
  return prev[L];
}

// One hybrid SA attempt seeded from the D&C row projection w.
// strategy 'plain': single-sample targeted moves (exp11).
// strategy 'steep': top-3 cells x 5 samples, soft-biased, restart-from-best (exp12).
// Returns {grid (Int8Array FILLED/EMPTY), cost} for the best grid found.
function v3SaAttempt(puzzle, w, soft, seed, strategy, moves, T0, T1) {
  const { width: W, height: H, rows, cols } = puzzle;
  const rng = mulberry32(seed);
  const wOne = new Float64Array(W).fill(1);
  const saGrid = [];
  for (let y = 0; y < H; y++) {
    const r = new Uint8Array(W);
    for (let x = 0; x < W; x++) r[x] = w[y * W + x];
    saGrid.push(r);
  }
  const colData = [];
  let totalCost = 0;
  for (let x = 0; x < W; x++) {
    const s = new Uint8Array(H);
    for (let y = 0; y < H; y++) s[y] = saGrid[y][x];
    const cd = saMakeColData(s, cols[x]);
    colData.push(cd);
    totalCost += cd.cost;
  }
  let best = totalCost;
  let bestGrid = saGrid.map((r) => r.slice());
  let sinceBest = 0;
  const wF = new Float64Array(W), wE = new Float64Array(W);
  const steep = strategy === 'steep';
  function rebuildColData() {
    totalCost = 0;
    for (let x = 0; x < W; x++) {
      const s = new Uint8Array(H);
      for (let y = 0; y < H; y++) s[y] = saGrid[y][x];
      colData[x] = saMakeColData(s, cols[x]);
      totalCost += colData[x].cost;
    }
  }
  function stallRestart() {
    for (let yy = 0; yy < H; yy++) saGrid[yy] = bestGrid[yy].slice();
    rebuildColData();
    if (steep) {
      for (let rr = 0; rr < 2; rr++) {
        const yy = (rng() * H) | 0;
        for (let t = 0; t < W; t++) {
          const sf = soft[yy * W + t];
          wF[t] = sf * 3 + 0.5; wE[t] = (1 - sf) * 3 + 0.5;
        }
        const nr = saSamplePlacementW(rows[yy], W, wF, wE, rng);
        if (nr) saGrid[yy] = nr;
      }
    } else {
      for (let rr = 0; rr < 5; rr++) {
        const yy = (rng() * H) | 0;
        const nr = saSamplePlacementW(rows[yy], W, wOne, wOne, rng);
        if (nr) saGrid[yy] = nr;
      }
    }
    rebuildColData();
    sinceBest = 0;
  }
  for (let m = 0; m < moves; m++) {
    const T = T0 * Math.pow(T1 / T0, m / moves);
    let y, newRow, changed;
    const r = rng();
    if (r < 0.75) {
      let x = -1;
      for (let t = 0; t < 8; t++) { const cx = (rng() * W) | 0; if (colData[cx].cost > 0) { x = cx; break; } }
      if (x < 0) {
        let any = false;
        for (let cx = 0; cx < W; cx++) if (colData[cx].cost > 0) { x = cx; any = true; break; }
        if (!any) break;
      }
      const cd = colData[x];
      if (steep) {
        const cands = [];
        for (let yy = 0; yy < H; yy++) cands.push([saFlipCost(cd, yy), yy]);
        cands.sort((a, b) => a[0] - b[0]);
        let bestCand = null;
        for (let ci = 0; ci < Math.min(3, cands.length); ci++) {
          const yy = cands[ci][1];
          const desired = cd.s[yy] ? 0 : 1;
          for (let t = 0; t < W; t++) {
            const sf = soft[yy * W + t];
            wF[t] = (sf * 3 + 0.5) * (saGrid[yy][t] === 1 ? 2 : 1);
            wE[t] = ((1 - sf) * 3 + 0.5) * (saGrid[yy][t] === 0 ? 2 : 1);
          }
          if (desired === 1) wE[x] = 0; else wF[x] = 0;
          for (let s = 0; s < 5; s++) {
            const nr = saSamplePlacementW(rows[yy], W, wF, wE, rng);
            if (!nr) continue;
            const ch = [];
            for (let t = 0; t < W; t++) if (nr[t] !== saGrid[yy][t]) ch.push(t);
            if (ch.length === 0) continue;
            let d = 0;
            for (const xx of ch) d += saFlipCost(colData[xx], yy) - colData[xx].cost;
            if (!bestCand || d < bestCand.delta) bestCand = { y: yy, newRow: nr, changed: ch, delta: d };
          }
        }
        if (!bestCand) continue;
        y = bestCand.y; newRow = bestCand.newRow; changed = bestCand.changed;
        const delta = bestCand.delta;
        if (delta <= 0 || rng() < Math.exp(-delta / T)) {
          for (const xx of changed) { const s = colData[xx].s; s[y] = newRow[xx]; colData[xx] = saMakeColData(s, cols[xx]); }
          saGrid[y] = newRow;
          totalCost += delta;
          if (totalCost < best) { best = totalCost; sinceBest = 0; bestGrid = saGrid.map((rr) => rr.slice()); }
        }
        sinceBest++;
        if (totalCost === 0) break;
        if (sinceBest > 2000) stallRestart();
        continue;
      }
      let bestY = -1, bestC = Infinity;
      const off = (rng() * H) | 0;
      for (let t = 0; t < H; t++) {
        const yy = (off + t) % H;
        const c = saFlipCost(cd, yy);
        if (c < bestC) { bestC = c; bestY = yy; }
      }
      y = bestY;
      const desired = cd.s[y] ? 0 : 1;
      for (let t = 0; t < W; t++) { wF[t] = saGrid[y][t] === 1 ? 4 : 1; wE[t] = saGrid[y][t] === 0 ? 4 : 1; }
      if (desired === 1) wE[x] = 0; else wF[x] = 0;
      newRow = saSamplePlacementW(rows[y], W, wF, wE, rng);
      if (!newRow) continue;
      changed = [];
      for (let t = 0; t < W; t++) if (newRow[t] !== saGrid[y][t]) changed.push(t);
      if (changed.length === 0) continue;
    } else if (r < 0.9) {
      y = (rng() * H) | 0;
      const bl = saBlocksOf(saGrid[y]);
      if (bl.length === 0) continue;
      const bi = (rng() * bl.length) | 0;
      const [a, b] = bl[bi];
      const dir = rng() < 0.5 ? -1 : 1;
      let ok = false;
      if (dir === 1 && b < W && saGrid[y][b] === 0 && (b + 1 >= W || saGrid[y][b + 1] === 0)) ok = true;
      if (dir === -1 && a > 0 && saGrid[y][a - 1] === 0 && (a - 2 < 0 || saGrid[y][a - 2] === 0)) ok = true;
      if (!ok) continue;
      newRow = saGrid[y].slice();
      if (dir === 1) { newRow[a] = 0; newRow[b] = 1; changed = [a, b]; }
      else { newRow[b - 1] = 0; newRow[a - 1] = 1; changed = [b - 1, a - 1]; }
    } else {
      y = (rng() * H) | 0;
      newRow = saSamplePlacementW(rows[y], W, wOne, wOne, rng);
      changed = [];
      for (let t = 0; t < W; t++) if (newRow[t] !== saGrid[y][t]) changed.push(t);
      if (changed.length === 0) continue;
    }
    let delta = 0;
    for (const x of changed) delta += saFlipCost(colData[x], y) - colData[x].cost;
    if (delta <= 0 || rng() < Math.exp(-delta / T)) {
      for (const x of changed) { const s = colData[x].s; s[y] = newRow[x]; colData[x] = saMakeColData(s, cols[x]); }
      saGrid[y] = newRow;
      totalCost += delta;
      if (totalCost < best) { best = totalCost; sinceBest = 0; bestGrid = saGrid.map((rr) => rr.slice()); }
    }
    sinceBest++;
    if (totalCost === 0) break;
    if (sinceBest > (steep ? 2000 : 5000)) stallRestart();
  }
  const grid = new Int8Array(W * H);
  for (let yy = 0; yy < H; yy++) for (let xx = 0; xx < W; xx++) grid[yy * W + xx] = bestGrid[yy][xx] === 1 ? FILLED : EMPTY;
  return { grid, cost: best };
}

// Big-puzzle solver: line solve, D&C, then the hybrid SA when close.
// Big-puzzle solver v4: line solve, D&C (3000 x 2), then the exact
// coordinate-descent finisher on the row projection. Near-misses
// (finisher cost <= 30) get the v3 SA attempts, the pair-DP move, a plain-SA
// retry from the finisher grid (S1), and one 6000-iter D&C restart.
function solvePuzzleBig(puzzle) {
  const { width: W, height: H, rows, cols } = puzzle;
  const dcPuz = { W, H, rows, cols };
  let Kmax = 0;
  for (const c of [...rows, ...cols]) if (c.length > Kmax) Kmax = c.length;
  const sc = makeScratch(Math.max(W, H), Kmax);
  const ps = makePscratch(Math.max(W, H), Kmax);
  const grid = new Int8Array(W * H);
  const st = lineSolve(dcPuz, grid, sc, null, null);
  if (st === 'solved') return { grid, solved: true };
  const dc = dcSolve(dcPuz, grid, ps, V3_DC_ITERS, V3_DC_RESTARTS, null, { beta: 0.1, spread: 0.2 });
  if (dc.solved) {
    const out = new Int8Array(W * H);
    for (let i = 0; i < W * H; i++) out[i] = dc.grid[i] === 1 ? FILLED : EMPTY;
    return { grid: out, solved: true };
  }
  // v4: exact coordinate-descent finisher on the row projection (closes
  // Type-A near-misses in ~10 ms; the SA attempts needed 1-4 s for the same).
  const rows0 = [];
  for (let y = 0; y < H; y++) {
    const r = new Uint8Array(W);
    for (let x = 0; x < W; x++) r[x] = dc.rowProj[y * W + x];
    rows0.push(r);
  }
  let bestRows = rows0;
  let bestCost = v4CoordDescent(puzzle, bestRows, 20).cost;
  if (DEBUG) console.error(`big ${W}x${H} dc unsolved finisher=${bestCost}`);
  if (bestCost === 0) return { grid: v4RowsToGrid(bestRows, W, H), solved: true };
  if (bestCost <= V4_NEAR_MAX) {
    // (a) The v3 SA attempts from the projection (proven Type-A solves).
    const attempts = [
      { strategy: 'plain', seed: 12345, T0: 0.5, T1: 0.01 },
      { strategy: 'steep', seed: 12345, T0: 0.2, T1: 0.005 },
    ];
    for (const a of attempts) {
      const r = v3SaAttempt(puzzle, dc.rowProj, dc.soft, a.seed, a.strategy, V3_SA_MOVES, a.T0, a.T1);
      if (DEBUG) console.error(`  sa ${a.strategy}/${a.seed}: cost=${r.cost}`);
      if (r.cost === 0) return { grid: r.grid, solved: true };
      const g = v4SaGridToRows(r, W, H);
      const f = v4CoordDescent(puzzle, g, 20);
      if (f.cost === 0) return { grid: v4RowsToGrid(g, W, H), solved: true };
      if (f.cost < bestCost) { bestCost = f.cost; bestRows = g; }
    }
    // (b) Exact pair-row moves on the candidate rows, when very close.
    // Candidate rows: rows where flipping a single cell in some bad column
    // would reduce that column's cost. Moves are applied to a copy and
    // adopted only if the exact cost improves (descent re-settles).
    if (bestCost <= V4_PAIR_MAX) {
      const cand = new Set();
      for (let x = 0; x < W; x++) {
        const s = new Uint8Array(H);
        for (let y = 0; y < H; y++) s[y] = bestRows[y][x];
        const cd = saMakeColData(s, cols[x]);
        if (cd.cost === 0) continue;
        for (let y = 0; y < H; y++) if (saFlipCost(cd, y) < cd.cost) cand.add(y);
      }
      const candArr = [...cand].slice(0, V4_PAIR_ROWS);
      for (let i = 0; i < candArr.length && bestCost > 0; i++) {
        for (let j = i + 1; j < candArr.length && bestCost > 0; j++) {
          const r = v4PairBestResponse(puzzle, bestRows, candArr[i], candArr[j]);
          if (!r || r.total >= bestCost) continue;
          const g = bestRows.map(row => new Uint8Array(row));
          g[candArr[i]] = r.p1; g[candArr[j]] = r.p2;
          const f = v4CoordDescent(puzzle, g, 20);
          if (f.cost === 0) return { grid: v4RowsToGrid(g, W, H), solved: true };
          if (f.cost < bestCost) { bestCost = f.cost; bestRows = g; }
        }
      }
    }
    // (c) S1: plain SA (T0=0.2) seeded from the best finisher grid, finisher
    // after each attempt. Measured: the most consistent improver, closes
    // fresh-B i007 (cost 2 -> 0) in ~100 ms.
    for (const seed of [12345, 777]) {
      const wFlat = new Float64Array(W * H);
      for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) wFlat[y * W + x] = bestRows[y][x];
      const r = v3SaAttempt(puzzle, wFlat, dc.soft, seed, 'plain', V3_SA_MOVES, 0.2, 0.005);
      if (DEBUG) console.error(`  sa1 ${seed}: cost=${r.cost}`);
      if (r.cost === 0) return { grid: r.grid, solved: true };
      const g = v4SaGridToRows(r, W, H);
      const f = v4CoordDescent(puzzle, g, 20);
      if (f.cost === 0) return { grid: v4RowsToGrid(g, W, H), solved: true };
      if (f.cost < bestCost) { bestCost = f.cost; bestRows = g; }
    }
    // (d) Escalation: one 6000-iter D&C restart (restart 1) + finisher.
    // Measured: closes fresh-D i008 (6000-iter restart-1 projection has
    // cost 4, finisher takes it to 0). Bounded to one restart (~6 s).
    if (bestCost > 0) {
      const dc2 = v4DcOneRestart(dcPuz, grid, ps, V4_ESC_ITERS, 1, 0.1, 0.2);
      if (dc2.solved) {
        const out = new Int8Array(W * H);
        for (let i = 0; i < W * H; i++) out[i] = dc2.grid[i] === 1 ? FILLED : EMPTY;
        return { grid: out, solved: true };
      }
      const g2 = [];
      for (let y = 0; y < H; y++) {
        const r2 = new Uint8Array(W);
        for (let x = 0; x < W; x++) r2[x] = dc2.rowProj[y * W + x];
        g2.push(r2);
      }
      const f2 = v4CoordDescent(puzzle, g2, 20);
      if (f2.cost === 0) return { grid: v4RowsToGrid(g2, W, H), solved: true };
      if (f2.cost < bestCost) { bestCost = f2.cost; bestRows = g2; }
    }
  }
  return { grid, solved: false };
}

// Dispatcher: big puzzles take the D&C + hybrid-SA path; smalls/mids keep
// the proven SA-guided-DFS flow.
function solvePuzzle(puzzle) {
  if (Math.max(puzzle.width, puzzle.height) > 55) {
    const r = solvePuzzleBig(puzzle);
    return { grid: r.grid, solved: r.solved, nodes: 0, cap: 0, budgetOut: false, probed: 0 };
  }
  return solvePuzzleSA(puzzle);
}

// ---------------------------------------------------------------- main
const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const ids = readdirSync(I).sort();
for (const id of ids) {
  const puzzle = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const { grid, solved, nodes, cap, budgetOut, probed } = solvePuzzle(puzzle);
  const { width: W, height: H } = puzzle;
  const lines = [];
  for (let y = 0; y < H; y++) {
    let s = '';
    for (let x = 0; x < W; x++) s += grid[y * W + x] === FILLED ? '#' : '.';
    lines.push(s);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), lines.join('\n') + '\n');
  if (DEBUG) {
    console.error(`${id} ${W}x${H} solved=${solved} nodes=${nodes}/${cap} budgetOut=${budgetOut} probed=${probed}`);
  }
}
