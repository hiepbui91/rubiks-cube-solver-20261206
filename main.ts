// Rubik's Cube solver for make.fun rubiks-cube-solver-01.
//
// My own implementation of Herbert Kociemba's two-phase algorithm, written
// from scratch for this entry: a cubie model, Kociemba coordinates with
// pruning tables, and an iterative-deepening two-phase search. Everything
// is budgeted by counting search nodes, never by the clock, so two runs on
// the same set write byte-identical outputs. Node 22, no dependencies.
//
// How it works, in brief:
//   Phase 1 searches (iterative deepening) for a short prefix that brings
//   the cube into the subgroup <U, D, R2, F2, L2, B2> (edges oriented, the
//   four middle-slice edges back in the slice, corners oriented).
//   Phase 2 finishes inside that subgroup with only U, U2, U', R2, F2, D,
//   D2, D', L2, B2. Pruning tables give admissible lower bounds for both
//   phases. The search first secures one solution of at most 22 moves, then
//   keeps looking for shorter ones until its per-cube node budget is spent.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const FACES = 'URFDLB';

// ---------------------------------------------------------------------------
// The cube: cubie model. cp/co hold the 8 corners (position, orientation),
// ep/eo the 12 edges. Corner order: URF UFL ULB UBR DFR DLF DBL DRB.
// Edge order: UR UF UL UB DR DF DL DB FR FL BL BR.
// A quarter turn is stored as: new piece at slot i comes from slot perm[i],
// gaining the orientation twist[i].

const QUARTER = [
  // U
  { cp: [3, 0, 1, 2, 4, 5, 6, 7], co: [0, 0, 0, 0, 0, 0, 0, 0],
    ep: [3, 0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  // R
  { cp: [4, 1, 2, 0, 7, 5, 6, 3], co: [2, 0, 0, 1, 1, 0, 0, 2],
    ep: [8, 1, 2, 3, 11, 5, 6, 7, 4, 9, 10, 0], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  // F
  { cp: [1, 5, 2, 3, 0, 4, 6, 7], co: [1, 2, 0, 0, 2, 1, 0, 0],
    ep: [0, 9, 2, 3, 4, 8, 6, 7, 1, 5, 10, 11], eo: [0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0] },
  // D
  { cp: [0, 1, 2, 3, 5, 6, 7, 4], co: [0, 0, 0, 0, 0, 0, 0, 0],
    ep: [0, 1, 2, 3, 5, 6, 7, 4, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  // L
  { cp: [0, 2, 6, 3, 4, 1, 5, 7], co: [0, 1, 2, 0, 0, 2, 1, 0],
    ep: [0, 1, 10, 3, 4, 5, 9, 7, 8, 2, 6, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  // B
  { cp: [0, 1, 3, 7, 4, 5, 2, 6], co: [0, 0, 1, 2, 0, 0, 2, 1],
    ep: [0, 1, 2, 11, 4, 5, 6, 10, 8, 9, 3, 7], eo: [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1] },
];

function newCube() {
  return {
    cp: [0, 1, 2, 3, 4, 5, 6, 7],
    co: [0, 0, 0, 0, 0, 0, 0, 0],
    ep: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
    eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  };
}

function applyQuarter(c, f) {
  const t = QUARTER[f];
  const cp = new Array(8);
  const co = new Array(8);
  const ep = new Array(12);
  const eo = new Array(12);
  for (let i = 0; i < 8; i++) {
    cp[i] = c.cp[t.cp[i]];
    co[i] = (c.co[t.cp[i]] + t.co[i]) % 3;
  }
  for (let i = 0; i < 12; i++) {
    ep[i] = c.ep[t.ep[i]];
    eo[i] = (c.eo[t.ep[i]] + t.eo[i]) % 2;
  }
  c.cp = cp;
  c.co = co;
  c.ep = ep;
  c.eo = eo;
}

// Move number m = face * 3 + power (0 quarter, 1 half, 2 counter-quarter).
function applyMove(c, m) {
  const f = (m / 3) | 0;
  const times = (m % 3) + 1;
  for (let k = 0; k < times; k++) applyQuarter(c, f);
}

function isSolved(c) {
  for (let i = 0; i < 8; i++) if (c.cp[i] !== i || c.co[i] !== 0) return false;
  for (let i = 0; i < 12; i++) if (c.ep[i] !== i || c.eo[i] !== 0) return false;
  return true;
}

const moveName = (m) => FACES[(m / 3) | 0] + ['', '2', "'"][m % 3];

// ---------------------------------------------------------------------------
// Facelets. The 54-letter string lists faces U, R, F, D, L, B, nine facelets
// each, row by row as seen from outside. Corner and edge spots below give,
// for each cubie slot, the string positions of its facelets.

const CORNER_SPOTS = [
  [8, 9, 20], [6, 18, 38], [0, 36, 47], [2, 45, 11],
  [29, 26, 15], [27, 44, 24], [33, 53, 42], [35, 17, 51],
];
const EDGE_SPOTS = [
  [5, 10], [7, 19], [3, 37], [1, 46], [32, 16], [28, 25],
  [30, 43], [34, 52], [23, 12], [21, 41], [50, 39], [48, 14],
];
const CORNER_PIECES = ['URF', 'UFL', 'ULB', 'UBR', 'DFR', 'DLF', 'DBL', 'DRB'];
const EDGE_PIECES = ['UR', 'UF', 'UL', 'UB', 'DR', 'DF', 'DL', 'DB', 'FR', 'FL', 'BL', 'BR'];
const CORNER_BY_KEY = new Map(CORNER_PIECES.map((k, i) => [k, i]));
const EDGE_BY_KEY = new Map(EDGE_PIECES.map((k, i) => [k, i]));

// The cube a facelet string names, or null when no cube has those facelets.
function fromFacelets(s) {
  if (typeof s !== 'string' || s.length !== 54) return null;
  for (let i = 0; i < 54; i++) if (FACES.indexOf(s[i]) < 0) return null;
  if (s[4] !== 'U' || s[13] !== 'R' || s[22] !== 'F' || s[31] !== 'D' || s[40] !== 'L' || s[49] !== 'B') return null;
  const c = newCube();
  const seenC = new Set();
  const seenE = new Set();
  for (let i = 0; i < 8; i++) {
    const spot = CORNER_SPOTS[i];
    let ori = -1;
    for (let k = 0; k < 3; k++) {
      const ch = s[spot[k]];
      if (ch === 'U' || ch === 'D') { ori = k; break; }
    }
    if (ori < 0) return null;
    const key = s[spot[ori]] + s[spot[(ori + 1) % 3]] + s[spot[(ori + 2) % 3]];
    const piece = CORNER_BY_KEY.get(key);
    if (piece === undefined || seenC.has(piece)) return null;
    seenC.add(piece);
    c.cp[i] = piece;
    c.co[i] = ori;
  }
  for (let i = 0; i < 12; i++) {
    const spot = EDGE_SPOTS[i];
    const a = s[spot[0]];
    const b = s[spot[1]];
    let piece = EDGE_BY_KEY.get(a + b);
    let ori = 0;
    if (piece === undefined) {
      piece = EDGE_BY_KEY.get(b + a);
      ori = 1;
    }
    if (piece === undefined || seenE.has(piece)) return null;
    seenE.add(piece);
    c.ep[i] = piece;
    c.eo[i] = ori;
  }
  if (toFacelets(c) !== s) return null;
  return c;
}

// The facelet string of a cube.
function toFacelets(c) {
  const out = new Array(54);
  out[4] = 'U';
  out[13] = 'R';
  out[22] = 'F';
  out[31] = 'D';
  out[40] = 'L';
  out[49] = 'B';
  for (let i = 0; i < 8; i++) {
    const piece = CORNER_PIECES[c.cp[i]];
    for (let n = 0; n < 3; n++) out[CORNER_SPOTS[i][(n + c.co[i]) % 3]] = piece[n];
  }
  for (let i = 0; i < 12; i++) {
    const piece = EDGE_PIECES[c.ep[i]];
    for (let n = 0; n < 2; n++) out[EDGE_SPOTS[i][(n + c.eo[i]) % 2]] = piece[n];
  }
  return out.join('');
}

// Parity (0 even, 1 odd) of the corner permutation, as an inversion count.
function cornerParity(c) {
  let s = 0;
  for (let i = 0; i < 8; i++) for (let j = i + 1; j < 8; j++) if (c.cp[i] > c.cp[j]) s++;
  return s % 2;
}

// ---------------------------------------------------------------------------
// Small combinatorics: binomials, permutation ranks (Lehmer code) and
// combination ranks. A combination is ranked by sum over its sorted
// positions p of C(p[i], i+1); decoding walks the largest fitting position
// down from the top. All values here stay far below 2^53, so plain numbers
// are exact.

function binom(n, k) {
  if (k < 0 || k > n) return 0;
  if (k > n - k) k = n - k;
  let r = 1;
  for (let i = 0; i < k; i++) r = (r * (n - i)) / (i + 1);
  return r;
}

const FACT = [1, 1, 2, 6, 24, 120, 720, 5040, 40320];

function permRank(a) {
  const n = a.length;
  let r = 0;
  for (let i = 0; i < n; i++) {
    let smaller = 0;
    for (let j = i + 1; j < n; j++) if (a[j] < a[i]) smaller++;
    r = r * (n - i) + smaller;
  }
  return r;
}

function permUnrank(rank, n, out) {
  const pool = [];
  for (let i = 0; i < n; i++) pool.push(i);
  for (let i = 0; i < n; i++) {
    const f = FACT[n - 1 - i];
    const q = (rank / f) | 0;
    out[i] = pool.splice(q, 1)[0];
    rank -= q * f;
  }
  return out;
}

function comboRank(pos, k) {
  let s = 0;
  for (let i = 0; i < k; i++) s += binom(pos[i], i + 1);
  return s;
}

function comboUnrank(idx, n, k, out) {
  let rest = idx;
  for (let i = k - 1; i >= 0; i--) {
    let p = i;
    while (p + 1 < n && binom(p + 1, i + 1) <= rest) p++;
    out[i] = p;
    rest -= binom(p, i + 1);
  }
  return out;
}

// ---------------------------------------------------------------------------
// Kociemba coordinates. Each has a read (from a cube) and a write (build a
// cube with that coordinate, everything else solved). Move tables are built
// by round-tripping through the cubie model, so a coordinate only has to be
// consistent with itself.
//
//   twist    0..2186   corner orientations, co[0..6] read base 3
//   flip     0..2047   edge orientations, eo[0..10] read base 2
//   slice    0..11879  where the four middle-slice edges are and in what
//                      order: combination (0..494) * 24 + permutation
//   corners6 0..20159  where corners URF..DLF are and in what order:
//                      combination over 8 slots (0..27) * 720 + permutation
//   edges6   0..20159  where edges UR..DF are and in what order, counted
//                      only inside the eight non-slice slots; meaningful
//                      only once the cube is in the phase-2 subgroup
//   urToUl   0..1319   where edges UR, UF, UL are and in what order
//   ubToDf   0..1319   where edges UB, DR, DF are and in what order
//
// urToUl and ubToDf together pin down edges6 at the phase-1/phase-2
// boundary (mergeEdges below): their three positions each, merged, give the
// six positions, and their two orders interleave into the order of six.

function twistOf(c) {
  let v = 0;
  for (let i = 0; i < 7; i++) v = v * 3 + c.co[i];
  return v;
}

function setTwist(c, v) {
  let sum = 0;
  for (let i = 6; i >= 0; i--) {
    c.co[i] = v % 3;
    sum += c.co[i];
    v = (v / 3) | 0;
  }
  c.co[7] = (3 - (sum % 3)) % 3;
}

function flipOf(c) {
  let v = 0;
  for (let i = 0; i < 11; i++) v = v * 2 + c.eo[i];
  return v;
}

function setFlip(c, v) {
  let sum = 0;
  for (let i = 10; i >= 0; i--) {
    c.eo[i] = v % 2;
    sum += c.eo[i];
    v = (v / 2) | 0;
  }
  c.eo[11] = (2 - (sum % 2)) % 2;
}

// Positions of the slice edges (8..11), in increasing slot order.
function slicePositions(c, out) {
  let n = 0;
  for (let i = 0; i < 12; i++) if (c.ep[i] >= 8) out[n++] = i;
  return out;
}

function sliceOf(c) {
  const pos = slicePositions(c, [0, 0, 0, 0]);
  const combo = comboRank(pos, 4);
  const order = [0, 0, 0, 0];
  for (let i = 0; i < 4; i++) order[i] = c.ep[pos[i]] - 8;
  return combo * 24 + permRank(order);
}

function setSlice(c, v) {
  const combo = (v / 24) | 0;
  const perm = v % 24;
  const pos = comboUnrank(combo, 12, 4, [0, 0, 0, 0]);
  const order = permUnrank(perm, 4, [0, 0, 0, 0]);
  // Slice edges go to their combination positions in the unranked order;
  // every other slot takes the remaining edges in order.
  const rest = [0, 1, 2, 3, 4, 5, 6, 7];
  let r = 0;
  for (let i = 0; i < 12; i++) {
    const k = pos.indexOf(i);
    if (k >= 0) {
      c.ep[i] = 8 + order[k];
    } else {
      c.ep[i] = rest[r++];
    }
  }
  for (let i = 0; i < 12; i++) c.eo[i] = 0;
}

function corners6Of(c) {
  const pos = [0, 0, 0, 0, 0, 0];
  const order = [0, 0, 0, 0, 0, 0];
  let n = 0;
  for (let i = 0; i < 8; i++) {
    if (c.cp[i] < 6) {
      pos[n] = i;
      order[n] = c.cp[i];
      n++;
    }
  }
  return comboRank(pos, 6) * 720 + permRank(order);
}

function setCorners6(c, v) {
  const combo = (v / 720) | 0;
  const perm = v % 720;
  const pos = comboUnrank(combo, 8, 6, [0, 0, 0, 0, 0, 0]);
  const order = permUnrank(perm, 6, [0, 0, 0, 0, 0, 0]);
  const placed = new Set(pos);
  const rest = [6, 7];
  let r = 0;
  for (let i = 0; i < 8; i++) {
    const k = pos.indexOf(i);
    if (k >= 0) c.cp[i] = order[k];
    else c.cp[i] = rest[r++];
  }
  for (let i = 0; i < 8; i++) c.co[i] = 0;
}

function edges6Of(c) {
  const pos = [0, 0, 0, 0, 0, 0];
  const order = [0, 0, 0, 0, 0, 0];
  let n = 0;
  for (let i = 0; i < 8; i++) {
    if (c.ep[i] < 6) {
      pos[n] = i;
      order[n] = c.ep[i];
      n++;
    }
  }
  return comboRank(pos, 6) * 720 + permRank(order);
}

function setEdges6(c, v) {
  const combo = (v / 720) | 0;
  const perm = v % 720;
  const pos = comboUnrank(combo, 8, 6, [0, 0, 0, 0, 0, 0]);
  const order = permUnrank(perm, 6, [0, 0, 0, 0, 0, 0]);
  const rest = [6, 7, 8, 9, 10, 11];
  let r = 0;
  for (let i = 0; i < 12; i++) {
    const k = pos.indexOf(i);
    if (k >= 0) c.ep[i] = order[k];
    else c.ep[i] = rest[r++];
  }
  for (let i = 0; i < 12; i++) c.eo[i] = 0;
}

// The two three-edge coordinates. `lo` is the first edge of the triple.
function tripleOf(c, lo) {
  const pos = [0, 0, 0];
  const order = [0, 0, 0];
  let n = 0;
  for (let i = 0; i < 12; i++) {
    if (c.ep[i] >= lo && c.ep[i] < lo + 3) {
      pos[n] = i;
      order[n] = c.ep[i] - lo;
      n++;
    }
  }
  return comboRank(pos, 3) * 6 + permRank(order);
}

function setTriple(c, lo, v) {
  const combo = (v / 6) | 0;
  const perm = v % 6;
  const pos = comboUnrank(combo, 12, 3, [0, 0, 0]);
  const order = permUnrank(perm, 3, [0, 0, 0]);
  const rest = [];
  for (let e = 0; e < 12; e++) if (e < lo || e >= lo + 3) rest.push(e);
  let r = 0;
  for (let i = 0; i < 12; i++) {
    const k = pos.indexOf(i);
    if (k >= 0) c.ep[i] = lo + order[k];
    else c.ep[i] = rest[r++];
  }
  for (let i = 0; i < 12; i++) c.eo[i] = 0;
}

const urToUlOf = (c) => tripleOf(c, 0);
const ubToDfOf = (c) => tripleOf(c, 3);
const setUrToUl = (c, v) => setTriple(c, 0, v);
const setUbToDf = (c, v) => setTriple(c, 3, v);

// Combine the two three-edge coordinates into edges6. Only valid once the
// cube is in the phase-2 subgroup, where all six edges sit in non-slice
// slots: then the two position sets merge into one six-set, and the two
// orders interleave into the order of six.
function mergeEdges(urToUl, ubToDf) {
  const pU = comboUnrank((urToUl / 6) | 0, 12, 3, [0, 0, 0]);
  const pD = comboUnrank((ubToDf / 6) | 0, 12, 3, [0, 0, 0]);
  const oU = permUnrank(urToUl % 6, 3, [0, 0, 0]);
  const oD = permUnrank(ubToDf % 6, 3, [0, 0, 0]);
  const p6 = [0, 0, 0, 0, 0, 0];
  let i = 0;
  let j = 0;
  let k = 0;
  while (i < 3 && j < 3) {
    if (pU[i] < pD[j]) p6[k++] = pU[i++];
    else p6[k++] = pD[j++];
  }
  while (i < 3) p6[k++] = pU[i++];
  while (j < 3) p6[k++] = pD[j++];
  const seq = [0, 0, 0, 0, 0, 0];
  let a = 0;
  let b = 0;
  for (let t = 0; t < 6; t++) {
    if (a < 3 && p6[t] === pU[a]) seq[t] = oU[a++];
    else seq[t] = 3 + oD[b++];
  }
  return comboRank(p6, 6) * 720 + permRank(seq);
}

// ---------------------------------------------------------------------------
// Move tables and pruning tables, built once at startup.
//
// A move table maps (coordinate, move) to the coordinate after the move. It
// is built by writing a coordinate into a scratch cube, turning the cube,
// and reading the coordinate back. For the eighteen moves the four powers
// of each face turn are walked in a row, so the scratch cube returns to
// where it started after each face.
//
// Pruning tables are breadth-first distances to solved, over a pair of
// coordinates, filled with a queue: every state is expanded once.

const N_TWIST = 2187;
const N_FLIP = 2048;
const N_SLICE = 11880;
const N_SLICE_COMBO = 495;
const N_SLICE_PERM = 24;
const N_CORNERS6 = 20160;
const N_EDGES6 = 20160;
const N_TRIPLE = 1320;

// Phase 2 moves: U U2 U' R2 F2 D D2 D' L2 B2.
const MOVES2 = [0, 1, 2, 4, 7, 9, 10, 11, 13, 16];
const IN_MOVES2 = new Uint8Array(18);
for (const m of MOVES2) IN_MOVES2[m] = 1;

// Moves allowed after a move of face `last` (6 means "no previous move"):
// never the same face twice running, and opposite faces only in the order
// U then D, R then L, F then B, which keeps each sequence in one spelling.
const NEXT1 = [];
const NEXT2 = [];
for (let last = 0; last <= 6; last++) {
  const a1 = [];
  const a2 = [];
  for (let f = 0; f < 6; f++) {
    if (last !== 6 && (f === last || f === last - 3)) continue;
    for (let p = 0; p < 3; p++) a1.push(f * 3 + p);
  }
  for (const m of MOVES2) {
    const f = (m / 3) | 0;
    if (last !== 6 && (f === last || f === last - 3)) continue;
    a2.push(m);
  }
  NEXT1.push(a1);
  NEXT2.push(a2);
}

const T = {};

function buildMoveTables() {
  const cube = newCube();

  // Full eighteen-move table for a coordinate with set/get on the cube.
  function fullTable(size, setFn, getFn) {
    const tab = new Int32Array(size * 18);
    for (let i = 0; i < size; i++) {
      setFn(cube, i);
      for (let f = 0; f < 6; f++) {
        for (let p = 0; p < 3; p++) {
          applyQuarter(cube, f);
          tab[i * 18 + f * 3 + p] = getFn(cube);
        }
        applyQuarter(cube, f);
      }
    }
    return tab;
  }

  T.twist = fullTable(N_TWIST, setTwist, twistOf);
  T.flip = fullTable(N_FLIP, setFlip, flipOf);
  T.slice = fullTable(N_SLICE, setSlice, sliceOf);
  T.corners6 = fullTable(N_CORNERS6, setCorners6, corners6Of);
  T.urToUl = fullTable(N_TRIPLE, setUrToUl, urToUlOf);
  T.ubToDf = fullTable(N_TRIPLE, setUbToDf, ubToDfOf);
  // edges6 is only read for phase-2 moves; its other entries are never
  // used, because a quarter turn of R, F, L or B leaves the subgroup and
  // the coordinate stops being defined there. The round trip still runs
  // for every move, so the phase-2 entries come from in-subgroup states.
  T.edges6 = fullTable(N_EDGES6, setEdges6, edges6Of);

  // The slice combination on its own: the combination after a move depends
  // only on the combination before, so it is read off the slice table.
  T.sliceCombo = new Int32Array(N_SLICE_COMBO * 18);
  for (let c = 0; c < N_SLICE_COMBO; c++) {
    for (let m = 0; m < 18; m++) {
      T.sliceCombo[c * 18 + m] = (T.slice[c * 24 * 18 + m] / 24) | 0;
    }
  }
  // The slice permutation on its own, for phase-2 moves. The representative
  // state has the slice edges sitting in the slice slots: that is the last
  // combination (494), so the coordinate is 494 * 24 + perm. A phase-2 move
  // keeps the slice edges in the slice slots, so the combination stays 494
  // and the low 24 of the result is the new permutation.
  T.slicePerm = new Int32Array(N_SLICE_PERM * 18);
  for (let p = 0; p < N_SLICE_PERM; p++) {
    for (const m of MOVES2) {
      T.slicePerm[p * 18 + m] =
        T.slice[((N_SLICE_COMBO - 1) * N_SLICE_PERM + p) * 18 + m] % N_SLICE_PERM;
    }
  }
}

function buildPruning(size, moveCount, next, start = 0) {
  const tab = new Uint8Array(size).fill(255);
  tab[start] = 0;
  const queue = new Int32Array(size);
  let head = 0;
  let tail = 0;
  queue[tail++] = start;
  while (head < tail) {
    const cur = queue[head++];
    const d = tab[cur];
    for (let m = 0; m < moveCount; m++) {
      const nxt = next(cur, m);
      if (tab[nxt] === 255) {
        tab[nxt] = d + 1;
        queue[tail++] = nxt;
      }
    }
  }
  return tab;
}

function buildPruningTables() {
  // Phase 1: (flip, slice combination) and (twist, slice combination).
  // The solved combination is the last one (494): the slice edges sit in
  // the four highest slots, and the ranking counts up from the lowest set
  // of positions. So the search starts at combination 494, not 0.
  const SOLVED_COMBO = N_SLICE_COMBO - 1;
  T.sliceFlip = buildPruning(N_FLIP * N_SLICE_COMBO, 18, (i, m) => {
    const slice = i % N_SLICE_COMBO;
    const flip = (i / N_SLICE_COMBO) | 0;
    return T.flip[flip * 18 + m] * N_SLICE_COMBO + T.sliceCombo[slice * 18 + m];
  }, SOLVED_COMBO);
  T.sliceTwist = buildPruning(N_TWIST * N_SLICE_COMBO, 18, (i, m) => {
    const slice = i % N_SLICE_COMBO;
    const twist = (i / N_SLICE_COMBO) | 0;
    return T.twist[twist * 18 + m] * N_SLICE_COMBO + T.sliceCombo[slice * 18 + m];
  }, SOLVED_COMBO);
  // Phase 2: (coordinate, slice permutation, corner parity), for both the
  // edge coordinate and the corner coordinate. A quarter turn flips corner
  // parity, a half turn leaves it.
  const phase2Next = (table) => (i, k) => {
    const m = MOVES2[k];
    const parity = i % 2;
    const perm = ((i / 2) | 0) % N_SLICE_PERM;
    const coord = (i / 2 / N_SLICE_PERM) | 0;
    const nextParity = parity ^ (m % 3 === 1 ? 0 : 1);
    return (table[coord * 18 + m] * N_SLICE_PERM + T.slicePerm[perm * 18 + m]) * 2 + nextParity;
  };
  T.phase2Edges = buildPruning(N_EDGES6 * N_SLICE_PERM * 2, 10, phase2Next(T.edges6));
  T.phase2Corners = buildPruning(N_CORNERS6 * N_SLICE_PERM * 2, 10, phase2Next(T.corners6));
}

function buildTables() {
  buildMoveTables();
  buildPruningTables();
}

// ---------------------------------------------------------------------------
// The search.
//
// Budgets are node counts. The first pass finds one solution of at most 22
// moves as fast as it can, so a cube is never left unanswered for lack of
// time; the second pass keeps hunting for shorter solutions with whatever
// nodes are left. A cube that needs more than the first-pass cap to find
// anything at all is picked up again by the second pass, which searches
// with the full remaining budget and no first-solution shortcut.

const MAX_LENGTH = 22;
const FIRST_PASS_NODES = 12000000;
const TOTAL_NODES_PER_CUBE = 20000000;

function solveCube(start) {
  const flip0 = flipOf(start);
  const twist0 = twistOf(start);
  const slice0 = sliceOf(start);
  const corners60 = corners6Of(start);
  const urToUl0 = urToUlOf(start);
  const ubToDf0 = ubToDfOf(start);
  const parity0 = cornerParity(start);

  const path = new Int8Array(48);
  let best = null;
  let bestLen = MAX_LENGTH + 1;
  let spent = 0;
  let stop = false;
  let firstMode = true;
  let limit = FIRST_PASS_NODES < TOTAL_NODES_PER_CUBE ? FIRST_PASS_NODES : TOTAL_NODES_PER_CUBE;

  const dist1 = (flip, twist, slice) => {
    const combo = (slice / N_SLICE_PERM) | 0;
    const a = T.sliceFlip[flip * N_SLICE_COMBO + combo];
    const b = T.sliceTwist[twist * N_SLICE_COMBO + combo];
    return a > b ? a : b;
  };

  const dist2 = (edges6, corners6, perm, parity) => {
    const a = T.phase2Edges[(edges6 * N_SLICE_PERM + perm) * 2 + parity];
    const b = T.phase2Corners[(corners6 * N_SLICE_PERM + perm) * 2 + parity];
    return a > b ? a : b;
  };

  // Depth-first phase 2 from depth `depth`, `togo` moves left. True when
  // the cube is solved exactly at the end of those moves.
  function phase2(depth, togo, edges6, corners6, perm, parity, last) {
    if (++spent > limit) {
      stop = true;
      return false;
    }
    if (togo === 0) return edges6 === 0 && corners6 === 0 && perm === 0 && parity === 0;
    if (dist2(edges6, corners6, perm, parity) > togo) return false;
    const next = NEXT2[last];
    for (let k = 0; k < next.length; k++) {
      const m = next[k];
      path[depth] = m;
      const flipParity = m % 3 === 1 ? 0 : 1;
      if (
        phase2(
          depth + 1,
          togo - 1,
          T.edges6[edges6 * 18 + m],
          T.corners6[corners6 * 18 + m],
          T.slicePerm[perm * 18 + m],
          parity ^ flipParity,
          (m / 3) | 0,
        )
      ) {
        return true;
      }
      if (stop) return false;
    }
    return false;
  }

  // Try to finish a phase-1 prefix of length d1 with phase 2, looking for
  // any total shorter than the best so far.
  function tryPhase2(d1, corners6, urToUl, ubToDf, perm, parity, lastFace) {
    const edges6 = mergeEdges(urToUl, ubToDf);
    const d2min = dist2(edges6, corners6, perm, parity);
    for (let d2 = d2min; d1 + d2 < bestLen; d2++) {
      if (phase2(d1, d2, edges6, corners6, perm, parity, lastFace)) {
        best = Array.from(path.subarray(0, d1 + d2));
        bestLen = d1 + d2;
        if (firstMode) stop = true;
        return;
      }
      if (stop) return;
    }
  }

  // Depth-first phase 1: prefixes of exactly `togo` more moves. Only the
  // three coordinates the phase-1 bound needs are carried along; the
  // coordinates phase 2 needs are replayed from the prefix when (and only
  // when) a prefix actually reaches the subgroup, which is rare.
  function phase1(depth, togo, flip, twist, slice, parity, last) {
    if (++spent > limit) {
      stop = true;
      return;
    }
    if (togo === 0) {
      if (dist1(flip, twist, slice) === 0 && (depth === 0 || !IN_MOVES2[path[depth - 1]])) {
        let corners6 = corners60;
        let urToUl = urToUl0;
        let ubToDf = ubToDf0;
        for (let i = 0; i < depth; i++) {
          const m = path[i];
          corners6 = T.corners6[corners6 * 18 + m];
          urToUl = T.urToUl[urToUl * 18 + m];
          ubToDf = T.ubToDf[ubToDf * 18 + m];
        }
        tryPhase2(
          depth,
          corners6,
          urToUl,
          ubToDf,
          slice % N_SLICE_PERM,
          parity,
          depth === 0 ? 6 : (path[depth - 1] / 3) | 0,
        );
      }
      return;
    }
    if (dist1(flip, twist, slice) > togo) return;
    const next = NEXT1[last];
    for (let k = 0; k < next.length; k++) {
      const m = next[k];
      path[depth] = m;
      const flipParity = m % 3 === 1 ? 0 : 1;
      phase1(
        depth + 1,
        togo - 1,
        T.flip[flip * 18 + m],
        T.twist[twist * 18 + m],
        T.slice[slice * 18 + m],
        parity ^ flipParity,
        (m / 3) | 0,
      );
      if (stop) return;
    }
  }

  function runPass() {
    for (let d1 = 0; d1 < bestLen && !stop; d1++) {
      phase1(0, d1, flip0, twist0, slice0, parity0, 6);
    }
  }

  runPass();
  firstMode = false;
  stop = false;
  limit = TOTAL_NODES_PER_CUBE;
  runPass();
  return best;
}

// ---------------------------------------------------------------------------
// Driver: read every instance under the input directory, solve it, write
// its solution. A cube that cannot be read or parsed still gets an (empty)
// answer file, so one bad instance never takes the other nine down.

function main() {
  buildTables();
  const inputDir = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  for (const id of readdirSync(inputDir).sort()) {
    let moves = null;
    try {
      const text = readFileSync(join(inputDir, id, 'cube.txt'), 'utf8').trim();
      const cube = fromFacelets(text);
      if (cube === null) throw new Error(`${id}/cube.txt names no cube`);
      moves = solveCube(cube);
      if (moves === null) throw new Error(`${id}: no solution found`);
    } catch (err) {
      console.error(String(err && err.message ? err.message : err));
      moves = null;
    }
    mkdirSync(join(outputDir, id), { recursive: true });
    writeFileSync(join(outputDir, id, 'solution.txt'), (moves ?? []).map(moveName).join(' ') + '\n');
  }
}

main();
