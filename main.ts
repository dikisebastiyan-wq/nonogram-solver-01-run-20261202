// Nonogram solver — original code, written from scratch for this competition.
// Strategy:
//   1. Exact line solving (forward/backward DP over block placements) to a
//      fixpoint, with a queue that only re-solves lines touched by a change.
//   2. Probing ("lookahead"): for each unknown cell, try both values with
//      propagation; a value that contradicts fixes the cell to the other one.
//      Repeated to a fixpoint, budgeted by probe count.
//   3. Deterministic search branching on whole-line placements of the most
//      constrained line, with single-cell branching as a fallback.
// All budgets are counted in work units (probes, search nodes), never wall
// clock, so two executions produce byte-identical output.
//
// Input:  /input/<id>/puzzle.txt  ("W H", H row-clue lines, W column-clue lines;
//         an empty clue is "0") — env MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR
//         override the paths, as the kit starter does.
// Output: /output/<id>/solution.txt — one line per row, '#' filled, '.' empty.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Deterministic work budgets (never time). The node budget is global across
// the whole set, so a harder final set can never push the run past the wall:
// worst case ≈ 6000 nodes × ~2 ms + probes ≈ 16 s on this machine.
const MAX_NODES_PER_PUZZLE = 1500;
const GLOBAL_NODE_BUDGET = 6000;
const MAX_PROBES_PER_PUZZLE = 12000;
const MAX_PROBE_PASSES = 30;
const MAX_PLACEMENTS_TO_ENUMERATE = 256;

// Total search nodes spent across all puzzles in this run.
let totalNodes = 0;

// Scratch buffers reused by lineSolve (single-threaded, never reentrant).
// Max line length 70, max block count 35.
const SCRATCH_W = 36;
const scratchPref = new Uint8Array(71 * SCRATCH_W);
const scratchSuff = new Uint8Array(72 * SCRATCH_W);
const scratchBad = new Int16Array(71);
const scratchDiff = new Int16Array(72);

// ---------------------------------------------------------------------------
// Line solving: given clue (block lengths) and vals (Int8Array, -1 unknown,
// 0 empty, 1 filled), compute forced cells into `forced` (-1 = still unknown,
// 0 / 1 = forced). Returns false on contradiction.
// ---------------------------------------------------------------------------
function lineSolve(clue, vals, n, forced) {
  const k = clue.length;
  const W = k + 1;
  let bad = 0;
  for (let i = 0; i < n; i++) {
    scratchBad[i] = bad;
    if (vals[i] === 0) bad++;
  }
  scratchBad[n] = bad;

  // pref[i][j]: first j blocks fit in cells [0, i).
  const pref = scratchPref;
  pref.fill(0, 0, (n + 1) * W);
  pref[0] = 1;
  for (let i = 1; i <= n; i++) {
    const base = i * W;
    const prev = (i - 1) * W;
    const vi = vals[i - 1];
    for (let j = 0; j <= k; j++) {
      let v = 0;
      if (pref[prev + j] && vi !== 1) v = 1;
      if (j > 0) {
        const len = clue[j - 1];
        const s = i - len;
        if (s >= 0 && (s === 0 || vals[s - 1] !== 1) && pref[s * W + j - 1] &&
            scratchBad[s + len] - scratchBad[s] === 0) v = 1;
      }
      pref[base + j] = v;
    }
  }
  if (!pref[n * W + k]) return false;

  // suff[i][j]: blocks j..k-1 fit in cells [i, n).
  const suff = scratchSuff;
  suff.fill(0, 0, (n + 2) * W);
  suff[n * W + k] = 1;
  for (let i = n - 1; i >= 0; i--) {
    const base = i * W;
    const next = (i + 1) * W;
    const vi = vals[i];
    for (let j = k; j >= 0; j--) {
      let v = 0;
      if (suff[next + j] && vi !== 1) v = 1;
      if (j < k) {
        const len = clue[j];
        const e = i + len;
        if (e <= n && scratchBad[e] - scratchBad[i] === 0) {
          if (e === n) {
            if (j + 1 === k) v = 1;
          } else if (vals[e] !== 1 && suff[(e + 1) * W + j + 1]) {
            v = 1;
          }
        }
      }
      suff[base + j] = v;
    }
  }

  // Cells that can be filled: mark ranges of every feasible block start.
  const diff = scratchDiff;
  diff.fill(0, 0, n + 1);
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= n; s++) {
      if ((s === 0 || vals[s - 1] !== 1) && pref[s * W + j] &&
          scratchBad[s + len] - scratchBad[s] === 0) {
        const e = s + len;
        if (e === n ? j + 1 === k : (vals[e] !== 1 && suff[(e + 1) * W + j + 1])) {
          diff[s]++;
          diff[e]--;
        }
      }
    }
  }
  let run = 0;
  for (let i = 0; i < n; i++) {
    run += diff[i];
    const canFill = run > 0 && vals[i] !== 0;
    let canEmpty = false;
    if (vals[i] !== 1) {
      for (let j = 0; j <= k; j++) {
        if (pref[i * W + j] && suff[(i + 1) * W + j]) { canEmpty = true; break; }
      }
    }
    if (!canEmpty && !canFill) return false;
    if (!canEmpty) forced[i] = 1;
    else if (!canFill) forced[i] = 0;
    else forced[i] = -1;
  }
  return true;
}

// Count placements of a line consistent with vals, capped at `cap` (returns
// cap+1 when the count exceeds cap). Same DP as lineSolve, counting.
function countPlacements(clue, vals, n, cap) {
  const k = clue.length;
  const W = k + 1;
  let bad = 0;
  const prefBad = new Int16Array(n + 1);
  for (let i = 0; i < n; i++) {
    prefBad[i] = bad;
    if (vals[i] === 0) bad++;
  }
  prefBad[n] = bad;
  const cnt = new Float64Array((n + 1) * W);
  cnt[0] = 1;
  for (let i = 1; i <= n; i++) {
    for (let j = 0; j <= k; j++) {
      let v = 0;
      if (vals[i - 1] !== 1) v += cnt[(i - 1) * W + j];
      if (j > 0) {
        const len = clue[j - 1];
        const s = i - len;
        if (s >= 0 && (s === 0 || vals[s - 1] !== 1) && prefBad[s + len] - prefBad[s] === 0) {
          v += cnt[s * W + j - 1];
        }
      }
      cnt[i * W + j] = v > cap ? cap + 1 : v;
    }
  }
  return cnt[n * W + k];
}

// Enumerate every placement of a line consistent with vals (caller guarantees
// the count is small). Each placement is an Int8Array of 0/1, length n.
function enumeratePlacements(clue, vals, n, out) {
  const k = clue.length;
  const cur = new Int8Array(n);
  const rec = (j, pos) => {
    if (j === k) {
      for (let i = pos; i < n; i++) if (vals[i] === 1) return;
      out.push(cur.slice());
      return;
    }
    const len = clue[j];
    let minTail = 0;
    for (let t = j + 1; t < k; t++) minTail += clue[t] + 1;
    for (let s = pos; s + len + minTail <= n; s++) {
      let ok = true;
      for (let i = pos; i < s; i++) if (vals[i] === 1) { ok = false; break; }
      if (ok && s + len < n && vals[s + len] === 1) ok = false;
      if (!ok) continue;
      for (let i = s; i < s + len; i++) if (vals[i] === 0) { ok = false; break; }
      if (!ok) continue;
      for (let i = s; i < s + len; i++) cur[i] = 1;
      rec(j + 1, s + len + 1);
      for (let i = s; i < s + len; i++) cur[i] = 0;
    }
  };
  rec(0, 0);
}

// ---------------------------------------------------------------------------
// Puzzle solver. Grid: Int8Array W*H, -1 unknown, 0 empty, 1 filled.
// ---------------------------------------------------------------------------
class Solver {
  constructor(width, height, rows, cols) {
    this.W = width;
    this.H = height;
    this.rows = rows;
    this.cols = cols;
    this.grid = new Int8Array(width * height).fill(-1);
    this.nodes = 0;
    this.probes = 0;
    this.budget = MAX_NODES_PER_PUZZLE;
    this.lineVals = new Int8Array(Math.max(width, height));
    this.forced = new Int8Array(Math.max(width, height));
    // Reused propagation queues (plain arrays: total pushes over one
    // propagation can exceed the number of lines).
    this.rowQ = [];
    this.colQ = [];
    this.inRow = new Uint8Array(height);
    this.inCol = new Uint8Array(width);
  }

  // Propagate to a fixpoint from the given dirty rows/cols. Returns false
  // on contradiction. Queue buffers are reused; callers pass fresh dirty
  // flags each call.
  propagate(rowDirty, colDirty) {
    const W = this.W, H = this.H;
    const grid = this.grid;
    const rowQ = this.rowQ, colQ = this.colQ;
    const inRow = this.inRow, inCol = this.inCol;
    inRow.fill(0);
    inCol.fill(0);
    rowQ.length = 0;
    colQ.length = 0;
    let rn = 0, cn = 0;
    for (let y = 0; y < H; y++) if (rowDirty[y]) { rowQ[rn++] = y; inRow[y] = 1; }
    for (let x = 0; x < W; x++) if (colDirty[x]) { colQ[cn++] = x; inCol[x] = 1; }
    let rh = 0, ch = 0;
    while (rh < rn || ch < cn) {
      while (rh < rn) {
        const y = rowQ[rh++];
        inRow[y] = 0;
        const base = y * W;
        for (let x = 0; x < W; x++) this.lineVals[x] = grid[base + x];
        if (!lineSolve(this.rows[y], this.lineVals, W, this.forced)) return false;
        for (let x = 0; x < W; x++) {
          const f = this.forced[x];
          if (f !== -1 && grid[base + x] === -1) {
            grid[base + x] = f;
            if (!inCol[x]) { colQ[cn++] = x; inCol[x] = 1; }
          }
        }
      }
      while (ch < cn) {
        const x = colQ[ch++];
        inCol[x] = 0;
        for (let y = 0; y < H; y++) this.lineVals[y] = grid[y * W + x];
        if (!lineSolve(this.cols[x], this.lineVals, H, this.forced)) return false;
        for (let y = 0; y < H; y++) {
          const f = this.forced[y];
          if (f !== -1 && grid[y * W + x] === -1) {
            grid[y * W + x] = f;
            if (!inRow[y]) { rowQ[rn++] = y; inRow[y] = 1; }
          }
        }
      }
    }
    return true;
  }

  propagateAll() {
    const rowDirty = new Uint8Array(this.H).fill(1);
    const colDirty = new Uint8Array(this.W).fill(1);
    return this.propagate(rowDirty, colDirty);
  }

  unknownCount() {
    let n = 0;
    const g = this.grid;
    for (let i = 0; i < g.length; i++) if (g[i] === -1) n++;
    return n;
  }

  isSolved() { return this.unknownCount() === 0; }

  verify() {
    const W = this.W, H = this.H;
    const clueOf = (cells) => {
      const out = [];
      let run = 0;
      for (const c of cells) {
        if (c === 1) run++;
        else if (run > 0) { out.push(run); run = 0; }
      }
      if (run > 0) out.push(run);
      return out;
    };
    const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
    for (let y = 0; y < H; y++) {
      const row = [];
      for (let x = 0; x < W; x++) row.push(this.grid[y * W + x]);
      if (!same(clueOf(row), this.rows[y])) return false;
    }
    for (let x = 0; x < W; x++) {
      const col = [];
      for (let y = 0; y < H; y++) col.push(this.grid[y * W + x]);
      if (!same(clueOf(col), this.cols[x])) return false;
    }
    return true;
  }

  // Trial: set cell (x,y) to v on a scratch copy and propagate. Returns
  // false when the trial contradicts. The live grid is untouched.
  trial(x, y, v) {
    const saved = this.grid.slice();
    const W = this.W;
    this.grid[y * W + x] = v;
    const rowDirty = new Uint8Array(this.H);
    const colDirty = new Uint8Array(this.W);
    rowDirty[y] = 1;
    colDirty[x] = 1;
    const ok = this.propagate(rowDirty, colDirty);
    this.grid.set(saved);
    return ok;
  }

  // Probing to a fixpoint: every unknown cell is tried both ways; a value
  // that contradicts fixes the cell. Budgeted by probe count.
  // Returns false on contradiction (cannot happen for a sound probe unless
  // the puzzle has no solution under the current assignments).
  probe() {
    const W = this.W;
    const grid = this.grid;
    for (let pass = 0; pass < MAX_PROBE_PASSES; pass++) {
      let fixedThisPass = false;
      for (let idx = 0; idx < grid.length; idx++) {
        if (grid[idx] !== -1) continue;
        if (this.probes >= MAX_PROBES_PER_PUZZLE) return true;
        const x = idx % W;
        const y = (idx / W) | 0;
        this.probes++;
        if (!this.trial(x, y, 1)) {
          grid[idx] = 0;
          const rowDirty = new Uint8Array(this.H);
          const colDirty = new Uint8Array(this.W);
          rowDirty[y] = 1;
          colDirty[x] = 1;
          if (!this.propagate(rowDirty, colDirty)) return false;
          fixedThisPass = true;
          continue;
        }
        if (this.probes >= MAX_PROBES_PER_PUZZLE) return true;
        this.probes++;
        if (!this.trial(x, y, 0)) {
          grid[idx] = 1;
          const rowDirty = new Uint8Array(this.H);
          const colDirty = new Uint8Array(this.W);
          rowDirty[y] = 1;
          colDirty[x] = 1;
          if (!this.propagate(rowDirty, colDirty)) return false;
          fixedThisPass = true;
        }
      }
      if (!fixedThisPass) return true;
    }
    return true;
  }

  // Pick the line with the fewest unknown cells (>0).
  pickLine() {
    const W = this.W, H = this.H;
    const grid = this.grid;
    let best = null;
    for (let y = 0; y < H; y++) {
      let u = 0;
      const base = y * W;
      for (let x = 0; x < W; x++) if (grid[base + x] === -1) u++;
      if (u > 0 && (!best || u < best.unknowns)) {
        best = { isRow: true, index: y, unknowns: u };
        if (u === 1) return best;
      }
    }
    for (let x = 0; x < W; x++) {
      let u = 0;
      for (let y = 0; y < H; y++) if (grid[y * W + x] === -1) u++;
      if (u > 0 && (!best || u < best.unknowns)) {
        best = { isRow: false, index: x, unknowns: u };
        if (u === 1) return best;
      }
    }
    return best;
  }

  search() {
    if (this.nodes >= this.budget || totalNodes >= GLOBAL_NODE_BUDGET) return false;
    this.nodes++;
    totalNodes++;
    if (this.isSolved()) return this.verify();
    const pick = this.pickLine();
    if (!pick) return this.verify();
    const W = this.W, H = this.H;
    const n = pick.isRow ? W : H;
    const clue = pick.isRow ? this.rows[pick.index] : this.cols[pick.index];
    for (let i = 0; i < n; i++) {
      this.lineVals[i] = pick.isRow ? this.grid[pick.index * W + i] : this.grid[i * W + pick.index];
    }
    const count = countPlacements(clue, this.lineVals, n, MAX_PLACEMENTS_TO_ENUMERATE);
    if (count === 0) return false; // No placement fits: contradiction.
    const saved = this.grid.slice();
    if (count >= 1 && count <= MAX_PLACEMENTS_TO_ENUMERATE) {
      const placements = [];
      enumeratePlacements(clue, this.lineVals, n, placements);
      for (const p of placements) {
        this.grid.set(saved);
        const rowDirty = new Uint8Array(H);
        const colDirty = new Uint8Array(W);
        if (pick.isRow) {
          const base = pick.index * W;
          for (let x = 0; x < W; x++) {
            if (this.grid[base + x] === -1) { this.grid[base + x] = p[x]; colDirty[x] = 1; }
          }
          rowDirty[pick.index] = 1;
        } else {
          for (let y = 0; y < H; y++) {
            if (this.grid[y * W + pick.index] === -1) { this.grid[y * W + pick.index] = p[y]; rowDirty[y] = 1; }
          }
          colDirty[pick.index] = 1;
        }
        if (this.propagate(rowDirty, colDirty) && this.search()) return true;
        if (this.nodes >= this.budget) { this.grid.set(saved); return false; }
      }
      this.grid.set(saved);
      return false;
    }
    // Too many placements: branch on a single unknown cell of this line.
    let bx = -1, by = -1;
    if (pick.isRow) {
      const base = pick.index * W;
      for (let x = 0; x < W; x++) if (this.grid[base + x] === -1) { bx = x; by = pick.index; break; }
    } else {
      for (let y = 0; y < H; y++) if (this.grid[y * W + pick.index] === -1) { bx = pick.index; by = y; break; }
    }
    for (const v of [1, 0]) {
      this.grid.set(saved);
      this.grid[by * W + bx] = v;
      const rowDirty = new Uint8Array(H);
      const colDirty = new Uint8Array(W);
      rowDirty[by] = 1;
      colDirty[bx] = 1;
      if (this.propagate(rowDirty, colDirty) && this.search()) return true;
      if (this.nodes >= this.budget) { this.grid.set(saved); return false; }
    }
    this.grid.set(saved);
    return false;
  }

  solve() {
    if (!this.propagateAll()) return false;
    if (this.isSolved()) return this.verify();
    if (!this.probe()) return false;
    if (this.isSolved()) return this.verify();
    return this.search();
  }
}

// ---------------------------------------------------------------------------
// Driver: one run over the whole set.
// ---------------------------------------------------------------------------
function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].trim().split(/\s+/).map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows = lines.slice(1, 1 + height).map(clue);
  const cols = lines.slice(1 + height, 1 + height + width).map(clue);
  return { width, height, rows, cols };
}

for (const id of readdirSync(INPUT_DIR).sort()) {
  const p = parsePuzzle(readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8'));
  const solver = new Solver(p.width, p.height, p.rows, p.cols);
  solver.solve();
  // Always write a valid-format grid: unknowns become empty.
  const out = [];
  for (let y = 0; y < p.height; y++) {
    let line = '';
    for (let x = 0; x < p.width; x++) line += solver.grid[y * p.width + x] === 1 ? '#' : '.';
    out.push(line);
  }
  mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
  writeFileSync(join(OUTPUT_DIR, id, 'solution.txt'), out.join('\n') + '\n');
}
