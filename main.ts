import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

type Puzzle = {
  w: number;
  h: number;
  rows: Int32Array[];
  cols: Int32Array[];
  rowSum: Int32Array;
  colSum: Int32Array;
};

function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split(/\r?\n/);
  const [w, h] = lines[0]!.trim().split(/\s+/).map(Number) as [number, number];
  const parseClues = (s: string): Int32Array => {
    const t = s.trim();
    if (!t || t === '0') return new Int32Array(0);
    return Int32Array.from(t.split(/\s+/).map(Number));
  };
  const rows: Int32Array[] = [];
  const cols: Int32Array[] = [];
  const rowSum = new Int32Array(h);
  const colSum = new Int32Array(w);
  for (let r = 0; r < h; r++) {
    const c = parseClues(lines[1 + r] ?? '');
    rows.push(c);
    let s = 0;
    for (let i = 0; i < c.length; i++) s += c[i]!;
    rowSum[r] = s;
  }
  for (let c = 0; c < w; c++) {
    const cl = parseClues(lines[1 + h + c] ?? '');
    cols.push(cl);
    let s = 0;
    for (let i = 0; i < cl.length; i++) s += cl[i]!;
    colSum[c] = s;
  }
  return { w, h, rows, cols, rowSum, colSum };
}

const MAX_L = 128;
const MAX_K = 64;
const prefDot = new Int32Array(MAX_L + 1);
const lineBuf = new Uint8Array(MAX_L);
const fwd = new Uint8Array((MAX_K + 1) * (MAX_L + 1));
const bwd = new Uint8Array((MAX_K + 1) * (MAX_L + 1));
const canFill = new Uint8Array(MAX_L);
const canDot = new Uint8Array(MAX_L);
const diffFill = new Int32Array(MAX_L + 1);
const changedIdx = new Int32Array(MAX_L);

function solveLine(
  grid: Uint8Array,
  start: number,
  step: number,
  L: number,
  clues: Int32Array,
): number {
  const K = clues.length;
  let unks = 0;
  for (let i = 0; i < L; i++) {
    const v = grid[start + i * step]!;
    lineBuf[i] = v;
    if (v === 0) unks++;
    prefDot[i + 1] = prefDot[i]! + (v === 1 ? 1 : 0);
  }
  if (K === 0) {
    let ch = 0;
    for (let i = 0; i < L; i++) {
      const v = lineBuf[i]!;
      if (v === 2) return -1;
      if (v === 0) {
        grid[start + i * step] = 1;
        changedIdx[ch++] = i;
      }
    }
    return ch;
  }
  if (unks === 0) {
    // Fast verification of complete line
    let blk = 0;
    let bi = 0;
    for (let i = 0; i < L; i++) {
      if (lineBuf[i] === 2) {
        blk++;
      } else if (blk > 0) {
        if (bi >= K || clues[bi++] !== blk) return -1;
        blk = 0;
      }
    }
    if (blk > 0) {
      if (bi >= K || clues[bi++] !== blk) return -1;
    }
    return bi === K ? 0 : -1;
  }

  const stride = L + 1;
  fwd.fill(0, 0, (K + 1) * stride);
  fwd[0] = 1;
  for (let p = 1; p <= L; p++) {
    fwd[p] = lineBuf[p - 1] !== 2 ? fwd[p - 1]! : 0;
  }

  for (let j = 1; j <= K; j++) {
    const b = clues[j - 1]!;
    const rowOff = j * stride;
    const prevOff = (j - 1) * stride;
    for (let p = 1; p <= L; p++) {
      let ok = 0;
      if (lineBuf[p - 1] !== 2 && fwd[rowOff + p - 1]) {
        ok = 1;
      } else if (p >= b) {
        const s = p - b;
        if (prefDot[p]! - prefDot[s]! === 0) {
          if (s === 0) {
            if (j === 1) ok = 1;
          } else if (lineBuf[s - 1] !== 2 && fwd[prevOff + s - 1]) {
            ok = 1;
          }
        }
      }
      fwd[rowOff + p] = ok;
    }
  }
  if (!fwd[K * stride + L]) return -1;

  bwd.fill(0, 0, (K + 1) * stride);
  bwd[K * stride + L] = 1;
  for (let p = L - 1; p >= 0; p--) {
    bwd[K * stride + p] = lineBuf[p] !== 2 ? bwd[K * stride + p + 1]! : 0;
  }

  for (let j = K - 1; j >= 0; j--) {
    const b = clues[j]!;
    const rowOff = j * stride;
    const nextOff = (j + 1) * stride;
    for (let p = L - 1; p >= 0; p--) {
      let ok = 0;
      if (lineBuf[p] !== 2 && bwd[rowOff + p + 1]) {
        ok = 1;
      } else if (p + b <= L) {
        const e = p + b;
        if (prefDot[e]! - prefDot[p]! === 0) {
          if (e === L) {
            if (j === K - 1) ok = 1;
          } else if (lineBuf[e] !== 2 && bwd[nextOff + e + 1]) {
            ok = 1;
          }
        }
      }
      bwd[rowOff + p] = ok;
    }
  }

  canFill.fill(0, 0, L);
  canDot.fill(0, 0, L);
  diffFill.fill(0, 0, L + 1);

  for (let j = 0; j < K; j++) {
    const b = clues[j]!;
    const prevOff = j * stride;
    const nextOff = (j + 1) * stride;
    for (let s = 0; s + b <= L; s++) {
      const e = s + b;
      if (prefDot[e]! - prefDot[s]! !== 0) continue;
      if (s === 0 ? j !== 0 : lineBuf[s - 1] === 2 || fwd[prevOff + s - 1] !== 1) continue;
      if (e === L ? j !== K - 1 : lineBuf[e] === 2 || bwd[nextOff + e + 1] !== 1) continue;
      diffFill[s]!++;
      diffFill[e]!--;
    }
  }

  let acc = 0;
  for (let i = 0; i < L; i++) {
    acc += diffFill[i]!;
    if (acc > 0) canFill[i] = 1;
  }

  for (let i = 0; i < L; i++) {
    if (lineBuf[i] === 2) continue;
    for (let j = 0; j <= K; j++) {
      if (fwd[j * stride + i] && bwd[j * stride + i + 1]) {
        canDot[i] = 1;
        break;
      }
    }
  }

  let ch = 0;
  for (let i = 0; i < L; i++) {
    const cf = canFill[i]!;
    const cd = canDot[i]!;
    if (!cf && !cd) return -1;
    if (lineBuf[i] === 0) {
      if (cf && !cd) {
        grid[start + i * step] = 2;
        changedIdx[ch++] = i;
      } else if (cd && !cf) {
        grid[start + i * step] = 1;
        changedIdx[ch++] = i;
      }
    }
  }
  return ch;
}

class Solver {
  p: Puzzle;
  work = 0;
  maxWork: number;
  q: Int32Array;
  inQ: Uint8Array;

  constructor(p: Puzzle, maxWork: number) {
    this.p = p;
    this.maxWork = maxWork;
    const totalLines = p.h + p.w;
    this.q = new Int32Array(totalLines * 4);
    this.inQ = new Uint8Array(totalLines);
  }

  propagate(grid: Uint8Array, dirtySeed?: number[]): number {
    const { w, h, rows, cols } = this.p;
    this.inQ.fill(0);
    let head = 0;
    let tail = 0;
    const push = (lid: number) => {
      if (!this.inQ[lid]) {
        this.inQ[lid] = 1;
        this.q[tail++] = lid;
        if (tail === this.q.length) tail = 0;
      }
    };

    if (dirtySeed) {
      for (let i = 0; i < dirtySeed.length; i++) push(dirtySeed[i]!);
    } else {
      for (let r = 0; r < h; r++) push(r);
      for (let c = 0; c < w; c++) push(h + c);
    }

    let gained = 0;
    while (head !== tail) {
      if (this.work >= this.maxWork) return gained;
      const lid = this.q[head++]!;
      if (head === this.q.length) head = 0;
      this.inQ[lid] = 0;
      this.work++;

      if (lid < h) {
        const res = solveLine(grid, lid * w, 1, w, rows[lid]!);
        if (res < 0) return -1;
        if (res > 0) {
          gained += res;
          for (let k = 0; k < res; k++) push(h + changedIdx[k]!);
        }
      } else {
        const c = lid - h;
        const res = solveLine(grid, c, w, h, cols[c]!);
        if (res < 0) return -1;
        if (res > 0) {
          gained += res;
          for (let k = 0; k < res; k++) push(changedIdx[k]!);
        }
      }
    }
    return gained;
  }

  isSolved(grid: Uint8Array): boolean {
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] === 0) return false;
    }
    return true;
  }

  pickCandidates(grid: Uint8Array, limit: number): Int32Array {
    const { w, h, rowSum, colSum } = this.p;
    const scored: { idx: number; sc: number }[] = [];
    for (let r = 0; r < h; r++) {
      const base = r * w;
      for (let c = 0; c < w; c++) {
        const idx = base + c;
        if (grid[idx] !== 0) continue;
        let nb = 0;
        if (r > 0 && grid[idx - w] !== 0) nb++;
        if (r + 1 < h && grid[idx + w] !== 0) nb++;
        if (c > 0 && grid[idx - 1] !== 0) nb++;
        if (c + 1 < w && grid[idx + 1] !== 0) nb++;
        const dens = (rowSum[r]! / w + colSum[c]! / h) * 10;
        scored.push({ idx, sc: nb * 100 + dens });
      }
    }
    scored.sort((a, b) => b.sc - a.sc || a.idx - b.idx);
    const n = Math.min(limit, scored.length);
    const out = new Int32Array(n);
    for (let i = 0; i < n; i++) out[i] = scored[i]!.idx;
    return out;
  }

  search(grid: Uint8Array, depth: number): Uint8Array | null {
    if (this.isSolved(grid)) return grid;
    if (this.work >= this.maxWork) return null;

    let bestIdx = -1;
    let bestScore = -1;
    let bestFirstVal = 2;
    let bestG1: Uint8Array | null = null;
    let bestG2: Uint8Array | null = null;

    const maxCands = depth === 0 ? 20 : depth <= 2 ? 8 : 4;
    while (this.work < this.maxWork) {
      if (this.isSolved(grid)) return grid;
      const cands = this.pickCandidates(grid, maxCands);
      if (cands.length === 0) return grid;

      let progress = false;
      bestIdx = -1;
      bestScore = -1;

      for (let ci = 0; ci < cands.length; ci++) {
        if (this.work >= this.maxWork) break;
        const idx = cands[ci]!;
        if (grid[idx] !== 0) continue;
        const r = Math.floor(idx / this.p.w);
        const c = idx % this.p.w;
        const seed = [r, this.p.h + c];

        const g2 = grid.slice();
        g2[idx] = 2;
        const p2 = this.propagate(g2, seed);

        const g1 = grid.slice();
        g1[idx] = 1;
        const p1 = this.propagate(g1, seed);

        if (p2 < 0 && p1 < 0) return null;

        if (p2 < 0) {
          grid[idx] = 1;
          if (this.propagate(grid, seed) < 0) return null;
          progress = true;
          continue;
        }
        if (p1 < 0) {
          grid[idx] = 2;
          if (this.propagate(grid, seed) < 0) return null;
          progress = true;
          continue;
        }

        let inter = 0;
        const dirty: number[] = [];
        for (let k = 0; k < grid.length; k++) {
          if (grid[k] === 0 && g1[k] !== 0 && g1[k] === g2[k]) {
            grid[k] = g1[k]!;
            dirty.push(Math.floor(k / this.p.w), this.p.h + (k % this.p.w));
            inter++;
          }
        }
        if (inter > 0) {
          if (this.propagate(grid, dirty) < 0) return null;
          progress = true;
          continue;
        }

        const mn = Math.min(p1, p2);
        const mx = Math.max(p1, p2);
        const sc = mn * 32 + mx;
        if (sc > bestScore) {
          bestScore = sc;
          bestIdx = idx;
          bestFirstVal = p2 >= p1 ? 2 : 1;
          bestG1 = g1;
          bestG2 = g2;
        }
        if (depth > 0 && mn >= 25) break;
      }

      if (!progress) break;
    }

    if (this.isSolved(grid)) return grid;
    if (this.work >= this.maxWork || bestIdx < 0) return null;

    const firstGrid = bestFirstVal === 2 ? bestG2! : bestG1!;
    const secondGrid = bestFirstVal === 2 ? bestG1! : bestG2!;

    const res1 = this.search(firstGrid, depth + 1);
    if (res1) return res1;
    if (this.work >= this.maxWork) return null;
    return this.search(secondGrid, depth + 1);
  }
}

function solvePuzzle(p: Puzzle): Uint8Array {
  const grid = new Uint8Array(p.w * p.h);
  const budget = p.w * p.h > 2500 ? 70_000 : 120_000;
  const solver = new Solver(p, budget);
  if (solver.propagate(grid) < 0) return grid;
  const solved = solver.search(grid, 0);
  return solved ?? grid;
}

for (const id of readdirSync(I).sort()) {
  const p = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const g = solvePuzzle(p);
  const lines: string[] = [];
  for (let r = 0; r < p.h; r++) {
    let row = '';
    const base = r * p.w;
    for (let c = 0; c < p.w; c++) {
      row += g[base + c] === 2 ? '#' : '.';
    }
    lines.push(row);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), lines.join('\n') + '\n');
}
