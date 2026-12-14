// Runs the site's JavaScript simulator (site/assets/js/simulator.js) on a task read as JSON
// from stdin and writes the result as JSON to stdout, for tests/test_simulator_parity.py.
//
// Tasks:
//   rank: rank each season's results (no fixtures left) with each of `seeds`.
//   simulate: simulate the remaining fixtures and return the position probabilities.
//   conditional: draw scores with a set outcome and return how often each score came up.
//   draws: read posterior draws from a Parquet file written by m1.draws_frame.
import { readFileSync } from "node:fs";
import * as simulator from "../site/assets/js/simulator.js";

const task = JSON.parse(readFileSync(0, "utf8"));

function seasonState(state) {
  return {
    nClubs: state.nClubs,
    playedHome: Int32Array.from(state.playedHome),
    playedAway: Int32Array.from(state.playedAway),
    playedHomeGoals: Int32Array.from(state.playedHomeGoals),
    playedAwayGoals: Int32Array.from(state.playedAwayGoals),
    fixtureHome: Int32Array.from(state.fixtureHome),
    fixtureAway: Int32Array.from(state.fixtureAway),
    deductions: Int32Array.from(state.deductions),
  };
}

function posteriorDraws(draws, nClubs) {
  return {
    nDraws: draws.intercept.length,
    nClubs,
    intercept: Float64Array.from(draws.intercept),
    home: Float64Array.from(draws.home),
    attack: Float64Array.from(draws.attack.flat()),
    defence: Float64Array.from(draws.defence.flat()),
  };
}

let result;
if (task.task === "rank") {
  // One draw and no fixtures left, so the simulated season is the given results.
  const draws = posteriorDraws(
    { intercept: [0], home: [0], attack: [Array(task.nClubs).fill(0)], defence: [Array(task.nClubs).fill(0)] },
    task.nClubs,
  );
  result = task.seeds.map((seed) =>
    task.seasons.map((season) => {
      const state = seasonState({ ...season, nClubs: task.nClubs, fixtureHome: [], fixtureAway: [] });
      return Array.from(simulator.simulatePositions(state, draws, new Int8Array(0), seed));
    }),
  );
} else if (task.task === "simulate") {
  const state = seasonState(task.state);
  const draws = posteriorDraws(task.draws, state.nClubs);
  const fixed = Int8Array.from(task.fixed);
  const positions = simulator.simulatePositions(state, draws, fixed, task.seed);
  const weights = task.evidence
    ? simulator.scenarioWeights(state, draws, fixed)
    : simulator.equalWeights(draws.nDraws);
  result = {
    probabilities: Array.from(simulator.positionProbabilities(positions, weights, state.nClubs)),
    weights: Array.from(weights),
    ess: simulator.effectiveSize(weights),
  };
} else if (task.task === "conditional") {
  const home = new Float64Array(simulator.MAX_GOALS + 1);
  const away = new Float64Array(simulator.MAX_GOALS + 1);
  const chances = simulator.outcomeChances(task.homeRate, task.awayRate, home, away);
  const random = simulator.mulberry32(task.seed);
  const counts = {};
  for (let i = 0; i < task.n; i++) {
    const score = simulator.conditionalScore(random(), task.outcome, home, away, chances).join("-");
    counts[score] = (counts[score] ?? 0) + 1;
  }
  result = counts;
} else if (task.task === "draws") {
  const file = readFileSync(task.path);
  const buffer = file.buffer.slice(file.byteOffset, file.byteOffset + file.byteLength);
  const draws = await simulator.readDraws(buffer, task.clubs);
  result = {
    nDraws: draws.nDraws,
    intercept: Array.from(draws.intercept),
    home: Array.from(draws.home),
    attack: Array.from(draws.attack),
    defence: Array.from(draws.defence),
  };
} else {
  throw new Error(`Unknown task: ${task.task}`);
}
process.stdout.write(JSON.stringify(result));
