// The scenario page's Web Worker: runs the season simulator (simulator.js) off the page's main
// thread. Messages from the page:
//   {type: "load", scenarios, drawsUrl}: the data/scenarios.json payload and the URL of M1's
//     draws. Replies {type: "ready", nDraws, baseline}, where baseline holds the position
//     chances with no results set (club-major, as positionProbabilities returns them).
//   {type: "run", fixed, evidence}: each remaining fixture's set outcome (-1 if not set)
//     and whether to reweight the draws. Replies {type: "result", probabilities, ess,
//     evidence}: ess is the reweighted draws' effective sample size, and evidence says
//     whether the reweighting was applied (it isn't below MIN_EFFECTIVE_SIZE).
// Errors reply {type: "error", message}.
import {
  effectiveSize,
  equalWeights,
  positionProbabilities,
  readDraws,
  scenarioWeights,
  simulatePositions,
} from "./simulator.js";

// Below this effective sample size, reweighted chances would rest on a handful of seasons, so
// the worker falls back to equal weights (points only).
const MIN_EFFECTIVE_SIZE = 100;
// Simulated positions are kept for this many recent sets of results, so switching the
// reweighting on and off, or undoing a pick, doesn't simulate again.
const CACHE_SIZE = 20;

let state;
let draws;
let seed;
const cache = new Map();

function seasonState(scenarios) {
  return {
    nClubs: scenarios.clubs.length,
    playedHome: Int32Array.from(scenarios.played.home),
    playedAway: Int32Array.from(scenarios.played.away),
    playedHomeGoals: Int32Array.from(scenarios.played.home_goals),
    playedAwayGoals: Int32Array.from(scenarios.played.away_goals),
    fixtureHome: Int32Array.from(scenarios.fixtures, (f) => f.home),
    fixtureAway: Int32Array.from(scenarios.fixtures, (f) => f.away),
    deductions: Int32Array.from(scenarios.deductions),
  };
}

function positionsFor(fixed) {
  const key = fixed.join(",");
  let positions = cache.get(key);
  if (positions) {
    cache.delete(key);
  } else {
    positions = simulatePositions(state, draws, fixed, seed);
    if (cache.size >= CACHE_SIZE) cache.delete(cache.keys().next().value);
  }
  cache.set(key, positions);
  return positions;
}

async function load({ scenarios, drawsUrl }) {
  const response = await fetch(drawsUrl);
  if (!response.ok) throw new Error(`Couldn't load ${drawsUrl}: ${response.status}`);
  draws = await readDraws(await response.arrayBuffer(), scenarios.clubs);
  state = seasonState(scenarios);
  seed = scenarios.seed;
  const none = new Int8Array(scenarios.fixtures.length).fill(-1);
  const baseline = positionProbabilities(positionsFor(none), equalWeights(draws.nDraws), state.nClubs);
  self.postMessage({ type: "ready", nDraws: draws.nDraws, baseline });
}

function run({ fixed, evidence }) {
  const outcomes = Int8Array.from(fixed);
  const positions = positionsFor(outcomes);
  let weights = evidence ? scenarioWeights(state, draws, outcomes) : equalWeights(draws.nDraws);
  const ess = effectiveSize(weights);
  const applied = evidence && ess >= MIN_EFFECTIVE_SIZE;
  if (evidence && !applied) weights = equalWeights(draws.nDraws);
  self.postMessage({
    type: "result",
    probabilities: positionProbabilities(positions, weights, state.nClubs),
    ess,
    evidence: applied,
  });
}

self.onmessage = async ({ data }) => {
  try {
    if (data.type === "load") await load(data);
    else if (data.type === "run") run(data);
  } catch (error) {
    self.postMessage({ type: "error", message: String(error) });
  }
};
