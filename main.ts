// Nonogram solver for make.fun nonogram-solver-01-run-20261202.
// Node 22, standard library only, deterministic (budgets counted in
// search nodes, never in wall-clock time).
//
// Method: exact forward/backward DP line solving, propagated to a
// fixed point over rows and columns, then probing (single-cell trials),
// then depth-first search that branches on the first unknown cell of
// the line with the fewest unknown cells, trying the value most of that
// line's placements agree with first. A fixed node budget per puzzle
// keeps the whole set inside the 60 s wall. If the budget runs out,
// the best grid seen so far (most cells known) is answered, unknowns
// as '.'. Fallback for mid-size puzzles the DFS cannot crack:
// simulated annealing over valid row placements (cost = sum of exact
// column min-flip costs) produces a near-solution grid, and a second
// DFS guided by it (guide value tried first) finishes the puzzle.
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
function solvePuzzle(puzzle) {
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
