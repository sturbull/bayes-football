// The scenario tool's season simulator: a JavaScript copy of the Python simulator in
// src/bayes_football/simulate.py and table.py, the importance weights for hypothetical
// results, and a reader for M1's posterior draws. It has no page code, so the scenario page's
// worker and the Node-based tests that compare it with the Python version
// (tests/test_simulator_parity.py) both import it.
//
// Each simulated season s uses posterior draw s and its own seeded random stream. Every
// remaining fixture takes two numbers from that stream, in fixture order, whether or not its
// result is set, so fixtures a scenario doesn't touch play out the same with and without it.
import { parquetMetadata, parquetRead } from "./hyparquet/index.js";

// Score grids run from 0 to MAX_GOALS goals a side, as in models/poisson.py; the probability
// beyond is negligible for any rate M1 gives a Championship side.
export const MAX_GOALS = 20;
// Outcome codes, in the order of OUTCOMES in backtest.py.
export const HOME_WIN = 0;
export const DRAW = 1;
export const AWAY_WIN = 2;

// A small, fast 32-bit generator (Mulberry32): returns uniform numbers in [0, 1).
export function mulberry32(seed) {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// Simulated season s's random stream.
function seasonStream(seed, season) {
  return mulberry32(Math.imul(season + 1, 0x9e3779b1) ^ seed);
}

// The Poisson(rate) quantile at u: the smallest k with P(X <= k) > u.
export function poissonQuantile(u, rate) {
  let k = 0;
  let p = Math.exp(-rate);
  let cdf = p;
  while (u >= cdf && k < 100) {
    k += 1;
    p *= rate / k;
    cdf += p;
  }
  return k;
}

// Poisson probabilities of 0 to MAX_GOALS goals, written into `out`.
function poissonGrid(rate, out) {
  out[0] = Math.exp(-rate);
  for (let k = 1; k <= MAX_GOALS; k++) out[k] = (out[k - 1] * rate) / k;
}

function outcomeOf(home, away) {
  return home > away ? HOME_WIN : home === away ? DRAW : AWAY_WIN;
}

// Probability mass of a home win, draw and away win for independent Poisson goals, over the
// score grid (not normalised). `home` and `away` are scratch arrays of MAX_GOALS + 1, left
// holding each side's goal probabilities.
export function outcomeChances(homeRate, awayRate, home, away) {
  poissonGrid(homeRate, home);
  poissonGrid(awayRate, away);
  const chances = [0, 0, 0];
  for (let h = 0; h <= MAX_GOALS; h++) {
    for (let a = 0; a <= MAX_GOALS; a++) chances[outcomeOf(h, a)] += home[h] * away[a];
  }
  return chances;
}

// A score with the given outcome, drawn from the score grid conditional on that outcome
// using one uniform number u. `home`, `away` and `chances` come from outcomeChances.
export function conditionalScore(u, outcome, home, away, chances) {
  let target = u * chances[outcome];
  for (let h = 0; h <= MAX_GOALS; h++) {
    for (let a = 0; a <= MAX_GOALS; a++) {
      if (outcomeOf(h, a) !== outcome) continue;
      target -= home[h] * away[a];
      if (target < 0) return [h, a];
    }
  }
  // Rounding can leave a sliver of probability; fall back on the outcome's simplest score.
  return outcome === HOME_WIN ? [1, 0] : outcome === DRAW ? [0, 0] : [0, 1];
}

// M1's posterior draws from the Parquet file m1.draws_frame writes (an ArrayBuffer), with
// clubs in the order of `clubs` (team ids), as simulatePositions takes them.
export async function readDraws(buffer, clubs) {
  const metadata = parquetMetadata(buffer);
  const nDraws = Number(metadata.num_rows);
  const nClubs = clubs.length;
  const draws = {
    nDraws,
    nClubs,
    intercept: new Float64Array(nDraws),
    home: new Float64Array(nDraws),
    attack: new Float64Array(nDraws * nClubs),
    defence: new Float64Array(nDraws * nClubs),
  };
  const clubIndex = new Map(clubs.map((club, c) => [club, c]));
  const seen = new Set();
  await parquetRead({
    file: buffer,
    metadata,
    onChunk: ({ columnName, columnData, rowStart }) => {
      seen.add(columnName);
      if (columnName === "intercept" || columnName === "home") {
        draws[columnName].set(columnData, rowStart);
        return;
      }
      const [parameter, club] = columnName.split(":");
      const c = clubIndex.get(club);
      if (c === undefined) throw new Error(`Draws for a club not in the league: ${club}`);
      for (let i = 0; i < columnData.length; i++) {
        draws[parameter][(rowStart + i) * nClubs + c] = columnData[i];
      }
    },
  });
  for (const club of clubs) {
    if (!seen.has(`attack:${club}`) || !seen.has(`defence:${club}`)) {
      throw new Error(`No draws for ${club}`);
    }
  }
  return draws;
}

// Both sides' scoring rates in a fixture under draw s, as in m1.Draws.log_rates.
function rates(draws, s, home, away) {
  const n = draws.nClubs;
  const base = draws.intercept[s];
  return [
    Math.exp(base + draws.home[s] + draws.attack[s * n + home] - draws.defence[s * n + away]),
    Math.exp(base + draws.attack[s * n + away] - draws.defence[s * n + home]),
  ];
}

// Club totals from results: points, goals for and against, wins and away goals.
function emptyTotals(nClubs) {
  return {
    points: new Int32Array(nClubs),
    goalsFor: new Int32Array(nClubs),
    goalsAgainst: new Int32Array(nClubs),
    wins: new Int32Array(nClubs),
    awayGoals: new Int32Array(nClubs),
  };
}

function addResult(totals, home, away, homeGoals, awayGoals) {
  totals.goalsFor[home] += homeGoals;
  totals.goalsAgainst[home] += awayGoals;
  totals.goalsFor[away] += awayGoals;
  totals.goalsAgainst[away] += homeGoals;
  totals.awayGoals[away] += awayGoals;
  if (homeGoals > awayGoals) {
    totals.points[home] += 3;
    totals.wins[home] += 1;
  } else if (homeGoals < awayGoals) {
    totals.points[away] += 3;
    totals.wins[away] += 1;
  } else {
    totals.points[home] += 1;
    totals.points[away] += 1;
  }
}

function copyTotals(from, to) {
  for (const key of Object.keys(from)) to[key].set(from[key]);
}

// Order clubs level on points, goal difference and goals scored, as _break_tie in table.py:
// results between these clubs only (points, goal difference, goals scored), then wins, then
// away goals, then a random draw standing in for disciplinary records and a play-off.
function breakTie(group, matches, totals, random) {
  const inGroup = new Set(group);
  const points = new Map(group.map((c) => [c, 0]));
  const scored = new Map(group.map((c) => [c, 0]));
  const conceded = new Map(group.map((c) => [c, 0]));
  for (let m = 0; m < matches.home.length; m++) {
    const home = matches.home[m];
    const away = matches.away[m];
    if (!inGroup.has(home) || !inGroup.has(away)) continue;
    const hg = matches.homeGoals[m];
    const ag = matches.awayGoals[m];
    scored.set(home, scored.get(home) + hg);
    conceded.set(home, conceded.get(home) + ag);
    scored.set(away, scored.get(away) + ag);
    conceded.set(away, conceded.get(away) + hg);
    if (hg > ag) points.set(home, points.get(home) + 3);
    else if (hg < ag) points.set(away, points.get(away) + 3);
    else {
      points.set(home, points.get(home) + 1);
      points.set(away, points.get(away) + 1);
    }
  }
  const draw = new Map(group.map((c) => [c, random()]));
  const keys = (c) => [
    points.get(c),
    scored.get(c) - conceded.get(c),
    scored.get(c),
    totals.wins[c],
    totals.awayGoals[c],
    draw.get(c),
  ];
  return group.toSorted((a, b) => {
    const [ka, kb] = [keys(a), keys(b)];
    for (let i = 0; i < ka.length; i++) if (ka[i] !== kb[i]) return kb[i] - ka[i];
    return 0;
  });
}

// Each club's finishing position (1 = top), written into `out`, by EFL Regulations section
// 3, rule 9, as finishing_positions in table.py. `matches` holds every result of the season
// (home, away, homeGoals, awayGoals arrays), for the head-to-head tiebreaker.
export function rankClubs(totals, deductions, matches, random, out) {
  const n = deductions.length;
  const points = (c) => totals.points[c] - deductions[c];
  const difference = (c) => totals.goalsFor[c] - totals.goalsAgainst[c];
  const order = Array.from({ length: n }, (_, c) => c).sort(
    (a, b) =>
      points(b) - points(a) ||
      difference(b) - difference(a) ||
      totals.goalsFor[b] - totals.goalsFor[a] ||
      a - b,
  );
  const level = (a, b) =>
    points(a) === points(b) &&
    difference(a) === difference(b) &&
    totals.goalsFor[a] === totals.goalsFor[b];
  for (let start = 0; start < n; ) {
    let end = start + 1;
    while (end < n && level(order[start], order[end])) end += 1;
    if (end - start > 1) {
      const sorted = breakTie(order.slice(start, end), matches, totals, random);
      order.splice(start, end - start, ...sorted);
    }
    start = end;
  }
  order.forEach((club, index) => {
    out[club] = index + 1;
  });
  return out;
}

// Finishing positions in every simulated season (Int8Array, season-major: seasons x clubs).
//
// `state` holds nClubs, the played results (playedHome, playedAway, playedHomeGoals,
// playedAwayGoals), the remaining fixtures (fixtureHome, fixtureAway) and each club's
// points deduction. `draws` holds nDraws, nClubs and the parameters (intercept and home,
// one per draw; attack and defence, draw-major). `fixed` gives each remaining fixture's set
// outcome, or -1 to simulate it. Season s uses draw s.
export function simulatePositions(state, draws, fixed, seed) {
  const { nClubs } = state;
  const nPlayed = state.playedHome.length;
  const nFixtures = state.fixtureHome.length;
  const base = emptyTotals(nClubs);
  for (let m = 0; m < nPlayed; m++) {
    addResult(base, state.playedHome[m], state.playedAway[m], state.playedHomeGoals[m], state.playedAwayGoals[m]);
  }
  const matches = {
    home: Int32Array.from([...state.playedHome, ...state.fixtureHome]),
    away: Int32Array.from([...state.playedAway, ...state.fixtureAway]),
    homeGoals: new Int32Array(nPlayed + nFixtures),
    awayGoals: new Int32Array(nPlayed + nFixtures),
  };
  matches.homeGoals.set(state.playedHomeGoals);
  matches.awayGoals.set(state.playedAwayGoals);
  const totals = emptyTotals(nClubs);
  const homeGrid = new Float64Array(MAX_GOALS + 1);
  const awayGrid = new Float64Array(MAX_GOALS + 1);
  const season = new Int8Array(nClubs);
  const positions = new Int8Array(draws.nDraws * nClubs);
  for (let s = 0; s < draws.nDraws; s++) {
    const random = seasonStream(seed, s);
    copyTotals(base, totals);
    for (let f = 0; f < nFixtures; f++) {
      const home = state.fixtureHome[f];
      const away = state.fixtureAway[f];
      const [homeRate, awayRate] = rates(draws, s, home, away);
      const u1 = random();
      const u2 = random();
      let homeGoals;
      let awayGoals;
      if (fixed[f] < 0) {
        homeGoals = poissonQuantile(u1, homeRate);
        awayGoals = poissonQuantile(u2, awayRate);
      } else {
        const chances = outcomeChances(homeRate, awayRate, homeGrid, awayGrid);
        [homeGoals, awayGoals] = conditionalScore(u1, fixed[f], homeGrid, awayGrid, chances);
      }
      matches.homeGoals[nPlayed + f] = homeGoals;
      matches.awayGoals[nPlayed + f] = awayGoals;
      addResult(totals, home, away, homeGoals, awayGoals);
    }
    rankClubs(totals, state.deductions, matches, random, season);
    positions.set(season, s * nClubs);
  }
  return positions;
}

// Importance weights for the set results, normalised to sum to 1. Draw s's weight is the
// chance it gives every set outcome (the product over set fixtures), so the weighted draws
// approximate the posterior M1 would have after seeing those results. Each chance is
// normalised over the three outcomes, as outcome_probabilities in models/poisson.py.
export function scenarioWeights(state, draws, fixed) {
  const logWeights = new Float64Array(draws.nDraws);
  const homeGrid = new Float64Array(MAX_GOALS + 1);
  const awayGrid = new Float64Array(MAX_GOALS + 1);
  for (let f = 0; f < fixed.length; f++) {
    if (fixed[f] < 0) continue;
    for (let s = 0; s < draws.nDraws; s++) {
      const [homeRate, awayRate] = rates(draws, s, state.fixtureHome[f], state.fixtureAway[f]);
      const chances = outcomeChances(homeRate, awayRate, homeGrid, awayGrid);
      logWeights[s] += Math.log(chances[fixed[f]] / (chances[0] + chances[1] + chances[2]));
    }
  }
  const top = Math.max(...logWeights);
  const weights = logWeights.map((w) => Math.exp(w - top));
  const total = weights.reduce((a, b) => a + b, 0);
  return weights.map((w) => w / total);
}

// Equal weights: the current posterior, or "points only".
export function equalWeights(nDraws) {
  return new Float64Array(nDraws).fill(1 / nDraws);
}

// The effective sample size of normalised weights: (sum w)^2 / sum w^2 = 1 / sum w^2.
export function effectiveSize(weights) {
  return 1 / weights.reduce((a, w) => a + w * w, 0);
}

// Weighted share of seasons each club finished in each position (Float64Array,
// club-major: clubs x positions).
export function positionProbabilities(positions, weights, nClubs) {
  const probabilities = new Float64Array(nClubs * nClubs);
  for (let s = 0; s < weights.length; s++) {
    for (let c = 0; c < nClubs; c++) {
      probabilities[c * nClubs + positions[s * nClubs + c] - 1] += weights[s];
    }
  }
  return probabilities;
}
