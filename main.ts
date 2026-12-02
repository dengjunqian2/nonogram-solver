// Nonogram solver for make.fun nonogram-solver-01-run-20261202.
// Node 22, standard library only, deterministic (budgets counted in
// search nodes, never in wall-clock time).
//
// Method: exact forward/backward DP line solving, propagated to a
// fixed point over rows and columns, then depth-first search that
// branches on the first unknown cell of the line with the fewest
// unknown cells, trying the value most of that line's placements
// agree with first. A fixed node budget per puzzle keeps the whole
// set inside the 60 s wall. If the budget runs out, the best grid
// seen so far (most cells known) is answered, unknowns as '.'.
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

// ---------------------------------------------------------------- search
function solvePuzzle(puzzle) {
  const { width: W, height: H } = puzzle;
  const cells = W * H;
  const cap = Math.min(600 + 2 * cells, 2000);
  const state = { nodes: 0, cap, best: null, bestKnown: -1, budgetOut: false, probed: 0 };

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
    const firstVal = majorityValue(puzzle, grid, branch);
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
    const firstVal = majorityValue(puzzle, grid, b2);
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
  // Phase 2: depth-first search on what is left.
  const solved = dfs(grid, true);
  const finalGrid = solved || state.best || grid;
  return { grid: finalGrid, solved: !!solved, nodes: state.nodes, cap, budgetOut: state.budgetOut, probed: state.probed };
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
