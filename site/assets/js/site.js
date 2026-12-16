// The interactive parts of the forecast site. Each page's template calls one entry point,
// home(), club(), scenarios(), howItWorks() or modelLog(), which fetches the site's JSON data
// and draws into the page's containers. The scenario page simulates in a Web Worker
// (scenario-worker.js).
// Static text (headings, the club header, legends) is rendered at build time by
// src/bayes_football/website.py.
//
// d3 and Observable Plot are pinned copies in this folder (see LICENSE-*.txt). They are UMD
// builds, so importing them for their side effects defines globalThis.d3 and globalThis.Plot.
import "./d3.min.js";
import "./plot.umd.min.js";

const Plot = globalThis.Plot;

// Observable Plot labels each mark's group with its type ("bar", "rule"), which ARIA doesn't
// allow on a plain <g> and which tells a screen reader nothing. The labels are removed, also
// from marks drawn later such as pointer tips; the chart's own aria-label describes it.
function plot(options) {
  const chart = Plot.plot(options);
  const strip = () => chart.querySelectorAll("g[aria-label]").forEach((g) => g.removeAttribute("aria-label"));
  strip();
  new MutationObserver(strip).observe(chart, { childList: true, subtree: true });
  return chart;
}

// Colours from assets/css/site.css.
const BACKGROUND = "#0e1013";
const SOFT = "#b9bfc8";
const ZONE_CLASS = {
  automatic_promotion: "promotion",
  play_offs: "play-offs",
  relegation: "relegation",
};
const ZONE_COLOUR = {
  automatic_promotion: "#f5b83d",
  play_offs: "#6fa8dc",
  relegation: "#ff8a80",
};
const PLOT_STYLE = {
  background: "transparent",
  color: SOFT,
  fontFamily: "Inter, system-ui, sans-serif",
  fontSize: "12px",
};

const MODELS = [
  {
    id: "m1",
    label: "M1 · Poisson ratings",
    note: "M1 rates each club's attack and defence from this season's results and plays out the remaining fixtures with those ratings.",
  },
  {
    id: "m2",
    label: "M2 · Partial pooling",
    note: "M2 rates clubs as M1 does, but learns from the results how far apart the clubs are, so it pulls ratings towards average as much as the season so far suggests.",
  },
  {
    id: "m0",
    label: "M0 · Equal strength",
    note: "M0 treats every club as equally strong, so only the points already won separate them. It is the baseline M1 has to beat.",
  },
];

// Formatting: the same rules as percent() and ordinal() in website.py ------------------------

function percent(p) {
  if (p >= 0.995) return ">99%";
  if (p <= 0) return "–";
  if (p < 0.005) return "<1%";
  return `${Math.round(p * 100)}%`;
}

function ordinal(n) {
  const suffixes = ["th", "st", "nd", "rd"];
  const v = n % 100;
  return n + (suffixes[(v - 20) % 10] || suffixes[v] || suffixes[0]);
}

function shortDate(iso) {
  return new Date(`${iso}T00:00:00`).toLocaleDateString("en-NZ", {
    weekday: "short",
    day: "numeric",
    month: "short",
  });
}

function channels(hex) {
  return [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16));
}

function rgba(hex, alpha) {
  const [r, g, b] = channels(hex);
  return `rgba(${r}, ${g}, ${b}, ${alpha})`;
}

// WCAG relative luminance of 0-255 channels, as relative_luminance() in website.py.
function luminance(rgb) {
  const [r, g, b] = rgb.map((c) => {
    const s = c / 255;
    return s <= 0.04045 ? s / 12.92 : ((s + 0.055) / 1.055) ** 2.4;
  });
  return 0.2126 * r + 0.7152 * g + 0.0722 * b;
}

function contrast(a, b) {
  const [hi, lo] = [luminance(a), luminance(b)].sort((x, y) => y - x);
  return (hi + 0.05) / (lo + 0.05);
}

// DOM helpers ------------------------------------------------------------------------------

function el(tag, attributes = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attributes)) {
    if (value === undefined || value === null || value === false) continue;
    if (key === "class") node.className = value;
    else if (key === "style") Object.assign(node.style, value);
    else node.setAttribute(key, value === true ? "" : value);
  }
  for (const child of children.flat()) {
    if (child === undefined || child === null || child === false) continue;
    node.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
  return node;
}

// A disc in the club's main colour with its three-letter code, in place of a crest.
function disc(club) {
  return el(
    "span",
    { class: "disc", "aria-hidden": "true", style: { background: club.band, color: club.band_text } },
    club.code,
  );
}

function tile(label, value, detail) {
  return el(
    "div",
    { class: "tile" },
    el("div", { class: "tile-label" }, label),
    el("div", { class: "tile-value" }, el("strong", {}, value), detail),
  );
}

function zone(forecast, id) {
  return forecast.zones.find((z) => z.zone === id);
}

function markedZone(forecast, place) {
  return forecast.zones.find((z) => ZONE_CLASS[z.zone] && place >= z.first && place <= z.last);
}

async function fetchJson(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`Couldn't load ${url}: ${response.status}`);
  return response.json();
}

// A row of buttons with one pressed, for options with an id and a label; calls onChange
// with the selected option's id.
function toggle(label, options, onChange) {
  const buttons = options.map((option) =>
    el("button", { type: "button", "data-option": option.id }, option.label),
  );
  const select = (id) => {
    for (const button of buttons) {
      button.setAttribute("aria-pressed", String(button.dataset.option === id));
    }
    onChange(id);
  };
  for (const button of buttons) {
    button.addEventListener("click", () => select(button.dataset.option));
  }
  return {
    element: el("div", { class: "toggle", role: "group", "aria-label": label }, buttons),
    select,
  };
}

// Home page --------------------------------------------------------------------------------

function summaryTiles(forecast, model) {
  const top = (zoneId) =>
    forecast.clubs.reduce((best, club) =>
      (club.forecast[model].zones[zoneId] ?? 0) > (best.forecast[model].zones[zoneId] ?? 0)
        ? club
        : best,
    );
  const favourite = top("champions");
  const down = top("relegation");
  return el(
    "div",
    { class: "tiles" },
    tile("Title favourite", percent(favourite.forecast[model].zones.champions ?? 0), favourite.short),
    tile("Most likely to go down", percent(down.forecast[model].zones.relegation ?? 0), down.short),
  );
}

const CELL_GREY = "#e2e6ec";
// Black or white text contrasts at least 4.58:1 with any fill, so every number meets WCAG AA.
const CELL_DARK = "#000000";
const CELL_LIGHT = "#ffffff";
// The heatmap's panel, under the cells: the .table-scroll background in assets/css/site.css.
const TABLE_BACKGROUND = "#121418";

// Grey for most rows; the hovered or focused row takes the club's colour. The number
// is black or white, whichever contrasts more with the cell as it shows on the page.
function paintCell(cell, p, colour) {
  const alpha = p > 0 ? Math.min(0.92, Math.sqrt(p) * 1.35) : 0;
  const fill = colour || CELL_GREY;
  cell.style.background = rgba(fill, alpha);
  const under = channels(TABLE_BACKGROUND);
  const shown = channels(fill).map((c, i) => alpha * c + (1 - alpha) * under[i]);
  cell.style.color =
    contrast(shown, channels(CELL_DARK)) > contrast(shown, channels(CELL_LIGHT)) ? CELL_DARK : CELL_LIGHT;
}

// A change in a probability as signed whole percentage points; empty when it rounds to 0.
function pointsChange(p, before) {
  const change = Math.round((p - before) * 100);
  if (change === 0) return "";
  return change > 0 ? `+${change}` : `−${-change}`;
}

// The position heatmap: one row per club, ordered by average finish under `model`, which
// separates clubs that share a most likely position. `root` leads from the page to the site's
// root, for the club links. With `baseline`, another model in each club's forecast, the zone
// columns also show the change from it.
function heatmap(forecast, model, { root = "", baseline = null, caption = null } = {}) {
  const positions = forecast.clubs[0].forecast[model].positions.length;
  const zoneWidth = baseline ? 6.5 : 4.5;
  const starts = new Set(
    forecast.zones.filter((z) => ZONE_CLASS[z.zone]).flatMap((z) => [z.first, z.last + 1]),
  );
  starts.delete(1);
  const playOffs = zone(forecast, "play_offs");
  const columns = [
    ["champions", "Title"],
    ["automatic_promotion", "Top 2"],
    ["play_offs", `${ordinal(playOffs.first)}–${ordinal(playOffs.last)}`],
    ["relegation", "Down"],
  ];

  const head = el(
    "tr",
    {},
    el("th", { scope: "col", style: { width: "3%" } }, "#"),
    el("th", { scope: "col", class: "club", style: { width: "13%" } }, "Club"),
    el("th", { scope: "col", class: "num", style: { width: "4%" } }, "Pts"),
    el("th", { scope: "col", class: "num stacked", style: { width: "4.4%" } }, "Most", el("br"), "likely"),
    Array.from({ length: positions }, (_, i) => {
      const place = i + 1;
      const z = markedZone(forecast, place);
      const classes = [z ? ZONE_CLASS[z.zone] : "", starts.has(place) ? "zone-start" : ""];
      return el(
        "th",
        {
          scope: "col",
          class: classes.join(" ").trim() || null,
          style: { width: `${(75.6 - columns.length * zoneWidth) / positions}%` },
        },
        place,
      );
    }),
    columns.map(([, label], i) =>
      el(
        "th",
        { scope: "col", class: `num${i === 0 ? " zone-start" : ""}`, style: { width: `${zoneWidth}%` } },
        label,
      ),
    ),
  );

  const clubs = [...forecast.clubs].sort(
    (a, b) => a.forecast[model].expected - b.forecast[model].expected,
  );
  const body = el("tbody");
  clubs.forEach((club, index) => {
    const f = club.forecast[model];
    const cells = f.positions.map((p, i) =>
      el(
        "td",
        { class: `cell${starts.has(i + 1) ? " zone-start" : ""}` },
        p >= 0.05 ? Math.round(p * 100) : "",
      ),
    );
    const name = el("a", { href: `${root}clubs/${club.id}.html` }, club.short);
    const row = el(
      "tr",
      {},
      el("td", { class: "rank" }, index + 1),
      el("th", { scope: "row", class: "club" }, el("div", { class: "club-cell" }, disc(club), name)),
      el("td", { class: "num", style: { color: SOFT } }, club.points),
      el("td", { class: "num", style: { fontWeight: 600 } }, ordinal(f.most_likely)),
      cells,
      columns.map(([id], i) =>
        el(
          "td",
          { class: `num${i === 0 ? " zone-start" : ""}` },
          percent(f.zones[id] ?? 0),
          baseline
            ? el(
                "span",
                { class: "change" },
                pointsChange(f.zones[id] ?? 0, club.forecast[baseline].zones[id] ?? 0),
              )
            : null,
        ),
      ),
    );
    const paint = (colour) => {
      f.positions.forEach((p, i) => paintCell(cells[i], p, colour));
      row.style.setProperty("--row-tint", colour ? rgba(colour, 0.08) : "transparent");
    };
    row.addEventListener("mouseenter", () => paint(club.colour));
    row.addEventListener("mouseleave", () => paint(null));
    name.addEventListener("focus", () => paint(club.colour));
    name.addEventListener("blur", () => paint(null));
    paint(null);
    body.append(row);
  });

  const label = caption ?? `Chance of each club finishing in each position, ${MODELS.find((m) => m.id === model).label}`;
  return el(
    "div",
    { class: "table-scroll" },
    el(
      "table",
      { class: "heatmap" },
      el("caption", { class: "visually-hidden" }, label),
      el("thead", {}, head),
      body,
    ),
  );
}

export async function home(dataUrl) {
  const forecast = await fetchJson(dataUrl);
  const summary = document.getElementById("summary");
  const note = document.getElementById("model-note");
  const table = document.getElementById("heatmap");
  const models = toggle("Model", MODELS, (model) => {
    summary.replaceChildren(summaryTiles(forecast, model));
    note.textContent = MODELS.find((m) => m.id === model).note;
    table.replaceChildren(heatmap(forecast, model));
  });
  document.getElementById("model-toggle").replaceChildren(models.element);
  models.select(MODELS[0].id);
}

// Club page --------------------------------------------------------------------------------

function positionChart(club, forecast) {
  const data = club.forecast.m1.positions.map((p, i) => ({ position: i + 1, p }));
  const mostLikely = data.reduce((best, d) => (d.p > best.p ? d : best));
  const zoneColour = (place) => {
    const z = markedZone(forecast, place);
    return z ? ZONE_COLOUR[z.zone] : "#3a404a";
  };
  return plot({
    style: PLOT_STYLE,
    height: 280,
    marginTop: 24,
    marginLeft: 0,
    marginRight: 0,
    ariaLabel: `Chance of ${club.name} finishing in each position`,
    ariaDescription: `Most likely finish: ${ordinal(mostLikely.position)} (${percent(mostLikely.p)}).`,
    x: { type: "band", label: null, tickSize: 0, padding: 0.15 },
    y: { axis: null },
    marks: [
      Plot.barY(data, {
        x: "position",
        y: "p",
        fill: club.colour,
        rx: 2,
        title: (d) => `${ordinal(d.position)}: ${percent(d.p)}`,
      }),
      Plot.text(
        data.filter((d) => d.p >= 0.03),
        { x: "position", y: "p", text: (d) => percent(d.p), dy: -8, fill: SOFT, fontWeight: 600, fontSize: 11 },
      ),
      // A strip under each bar in its zone's colour, as in the home page's table header.
      Plot.barY(data, {
        x: "position",
        y1: -mostLikely.p * 0.04,
        y2: -mostLikely.p * 0.015,
        fill: (d) => zoneColour(d.position),
      }),
    ],
  });
}

function ratingChart(clubId, ratings, colour) {
  const all = Object.entries(ratings).map(([id, r]) => ({ id, ...r }));
  const own = all.filter((r) => r.id === clubId);
  const limit =
    Math.ceil(Math.max(...all.flatMap((r) => [Math.abs(r.q05), Math.abs(r.q95)])) * 10) / 10;
  return plot({
    style: PLOT_STYLE,
    height: 52,
    marginTop: 6,
    marginBottom: 6,
    marginLeft: 10,
    marginRight: 10,
    x: { domain: [-limit, limit], axis: null },
    y: { axis: null, domain: [0, 1] },
    marks: [
      Plot.ruleY([0.5], { stroke: "#22262d", strokeWidth: 2 }),
      Plot.ruleX([0], { stroke: "#6b7280", y1: 0.1, y2: 0.9 }),
      Plot.tickX(
        all.filter((r) => r.id !== clubId),
        { x: "mean", y1: 0.3, y2: 0.7, stroke: "#565d68", strokeWidth: 2 },
      ),
      Plot.ruleY(own, {
        x1: "q05",
        x2: "q95",
        y: 0.5,
        stroke: colour,
        strokeOpacity: 0.6,
        strokeWidth: 10,
        strokeLinecap: "round",
      }),
      Plot.dot(own, { x: "mean", y: 0.5, r: 8, fill: colour, stroke: BACKGROUND, strokeWidth: 3 }),
    ],
  });
}

function ratingRows(club, details) {
  const rows = [
    ["attack", "Attack", "Scores", "Fewer goals", "More goals", 1],
    ["defence", "Defence", "Concedes", "Leakier", "Tighter", -1],
  ];
  return rows.map(([key, label, verb, low, high, sign]) => {
    const r = details.ratings[key][club.id];
    const change = Math.round((Math.exp(sign * r.mean) - 1) * 100);
    const text =
      change === 0
        ? `${verb} about as many goals as average`
        : `${verb} about ${Math.abs(change)}% ${change > 0 ? "more" : "fewer"} goals than average`;
    const chart = ratingChart(club.id, details.ratings[key], club.colour);
    chart.setAttribute("role", "img");
    chart.setAttribute("aria-label", `${label} rating: ${text}`);
    return el(
      "div",
      {},
      el("div", { class: "rating-head" }, el("span", {}, label), el("span", {}, text)),
      chart,
      el("div", { class: "rating-scale" }, el("span", {}, low), el("span", {}, high)),
    );
  });
}

// The zones charted over the season: id, label, colour and whether the line is dashed.
const HISTORY_ZONES = [
  ["champions", "Title", ZONE_COLOUR.automatic_promotion, true],
  ["automatic_promotion", "Top 2", ZONE_COLOUR.automatic_promotion, false],
  ["play_offs", "Play-offs", ZONE_COLOUR.play_offs, false],
  ["relegation", "Relegation", ZONE_COLOUR.relegation, false],
];

function matchdayAxis(matchdays) {
  return {
    domain: [0, matchdays],
    ticks: [0, 10, 20, 30, 40, matchdays],
    label: "Matchday",
    labelAnchor: "center",
    labelArrow: "none",
    labelOffset: 34,
  };
}

function zoneHistoryChart(club, history, forecast, matchdays, width) {
  const playOffs = zone(forecast, "play_offs");
  const zones = HISTORY_ZONES.map(([id, label, colour, dashed]) => ({
    label: id === "play_offs" ? `${label} (${ordinal(playOffs.first)}–${ordinal(playOffs.last)})` : label,
    colour,
    dashed,
    points: history.map((r) => ({ matchday: r.matchday, p: r.zones[id] ?? 0 })),
  }));
  const latest = zones.map((z) => `${z.label} ${percent(z.points.at(-1)?.p ?? 0)}`).join(", ");
  const chart = plot({
    style: PLOT_STYLE,
    width,
    height: 320,
    marginTop: 12,
    marginLeft: 48,
    marginRight: 12,
    marginBottom: 40,
    x: matchdayAxis(matchdays),
    y: { domain: [0, 1], ticks: 5, tickFormat: (d) => `${Math.round(d * 100)}%`, grid: true, label: null },
    marks: zones.flatMap((z) => [
      Plot.lineY(z.points, {
        x: "matchday",
        y: "p",
        stroke: z.colour,
        strokeWidth: 2,
        strokeDasharray: z.dashed ? "5,4" : null,
      }),
      Plot.dot(z.points, {
        x: "matchday",
        y: "p",
        r: 2.5,
        fill: z.colour,
        title: (d) => `${z.label} after matchday ${Math.floor(d.matchday)}: ${percent(d.p)}`,
      }),
    ]),
  });
  chart.setAttribute("role", "img");
  chart.setAttribute("aria-label", `${club.name}'s chances after each matchday. Latest: ${latest}.`);
  return el(
    "div",
    {},
    legendKey(zones.map((z) => [z.colour, z.label, z.dashed])),
    chart,
  );
}

// One rating over the season, as goals scored (attack) or conceded (defence) compared with
// an average club. The defence scale is reversed, so up is better on both. `limit` is the
// largest rating, in either direction, across every club's history, so all clubs share axes.
function ratingHistoryChart(club, history, key, limit, matchdays, width) {
  const sign = key === "attack" ? 1 : -1;
  const change = (rating) => Math.exp(sign * rating) - 1;
  const points = history
    .filter((r) => r[key])
    .map((r) => ({
      matchday: r.matchday,
      mean: change(r[key].mean),
      low: change(r[key].q05),
      high: change(r[key].q95),
    }));
  const signed = (d) => `${d > 0 ? "+" : d < 0 ? "−" : ""}${Math.abs(Math.round(d * 100))}%`;
  const chart = plot({
    style: PLOT_STYLE,
    width,
    height: 170,
    marginTop: 10,
    marginLeft: 44,
    marginRight: 12,
    marginBottom: 40,
    x: matchdayAxis(matchdays),
    y: {
      domain: [Math.exp(-limit) - 1, Math.exp(limit) - 1],
      reverse: sign < 0,
      ticks: 5,
      tickFormat: signed,
      grid: true,
      label: null,
    },
    marks: [
      Plot.ruleY([0], { stroke: "#6b7280" }),
      Plot.areaY(points, { x: "matchday", y1: "low", y2: "high", fill: club.colour, fillOpacity: 0.25 }),
      Plot.lineY(points, { x: "matchday", y: "mean", stroke: club.colour, strokeWidth: 2 }),
      Plot.dot(points.slice(-1), { x: "matchday", y: "mean", r: 4, fill: club.colour, stroke: BACKGROUND, strokeWidth: 2 }),
    ],
  });
  const label = key === "attack" ? "Attack" : "Defence";
  const scale = key === "attack" ? "Goals scored vs average" : "Goals conceded vs average, fewer at the top";
  chart.setAttribute("role", "img");
  chart.setAttribute(
    "aria-label",
    `${label} rating after each matchday: ${scale}. Latest ${signed(points.at(-1)?.mean ?? 0)}.`,
  );
  return el("div", {}, el("div", { class: "rating-head" }, el("span", {}, label), el("span", {}, scale)), chart);
}

// A list that shows `initial` rows and a button to show the rest.
function expandable(items, initial, render) {
  const list = el("div", {}, items.slice(0, initial).map(render));
  if (items.length <= initial) return list;
  const button = el("button", { type: "button", class: "more" }, `Show all ${items.length}`);
  button.addEventListener("click", () => {
    list.replaceChildren(...items.map(render));
    button.remove();
  });
  return el("div", {}, list, button);
}

function resultRow(names) {
  return (m) => {
    const result = m.for > m.against ? "W" : m.for === m.against ? "D" : "L";
    return el(
      "div",
      { class: "match" },
      el("span", { class: `result ${result}`, "aria-label": { W: "Won", D: "Drew", L: "Lost" }[result] }, result),
      el("span", { class: "when" }, shortDate(m.date)),
      el("span", { class: "venue", "aria-label": m.venue === "H" ? "Home" : "Away" }, m.venue),
      el("span", { class: "opponent" }, names[m.opponent] ?? m.opponent),
      el("span", { class: "score" }, `${m.for}–${m.against}`),
    );
  };
}

function fixtureRow(names) {
  return (m) =>
    el(
      "div",
      { class: "match" },
      el("span", { class: "when" }, shortDate(m.date)),
      el("span", { class: "venue", "aria-label": m.venue === "H" ? "Home" : "Away" }, m.venue),
      el("span", { class: "opponent" }, names[m.opponent] ?? m.opponent),
    );
}

export async function club(clubId, forecastUrl, detailsUrl) {
  const [forecast, details] = await Promise.all([fetchJson(forecastUrl), fetchJson(detailsUrl)]);
  const club = forecast.clubs.find((c) => c.id === clubId);
  const names = Object.fromEntries(forecast.clubs.map((c) => [c.id, c.short]));
  document.getElementById("position-chart").replaceChildren(positionChart(club, forecast));
  document.getElementById("ratings").replaceChildren(...ratingRows(club, details));
  const history = details.history[clubId];
  const matchdays = 2 * (forecast.clubs.length - 1);
  const limit = Math.max(
    ...Object.values(details.history).flatMap((readings) =>
      readings.flatMap((r) => [r.attack, r.defence].flatMap((x) => (x ? [Math.abs(x.q05), Math.abs(x.q95)] : []))),
    ),
  );
  const zoneBox = document.getElementById("zone-history");
  zoneBox.replaceChildren(zoneHistoryChart(club, history, forecast, matchdays, zoneBox.clientWidth));
  const ratingBox = document.getElementById("rating-history");
  ratingBox.replaceChildren(
    ...["attack", "defence"].map((key) =>
      ratingHistoryChart(club, history, key, limit, matchdays, ratingBox.clientWidth),
    ),
  );
  document
    .getElementById("results")
    .replaceChildren(expandable(details.results[clubId], 6, resultRow(names)));
  document
    .getElementById("fixtures")
    .replaceChildren(expandable(details.fixtures[clubId], 6, fixtureRow(names)));
}

// Scenarios page ---------------------------------------------------------------------------

// Below this effective sample size the readout warns that the chances are rough. The worker
// stops reweighting below its own, lower threshold.
const ROUGH_EFFECTIVE_SIZE = 1000;
const OUTCOMES = ["Home", "Draw", "Away"];
const EVIDENCE = [
  {
    id: "ratings",
    label: "Update ratings",
    note: "A result you set also changes how M1 rates both clubs, so it shifts their other fixtures too.",
  },
  {
    id: "points",
    label: "Points only",
    note: "A result you set adds its points and goals, and nothing else changes: the clubs keep their current ratings.",
  },
];
const SET_ONLY = "set";

// A forecast entry like the ones in forecast.json, from one club's position chances.
function forecastEntry(positions, zones) {
  const p = Array.from(positions);
  const sum = (first, last) => p.slice(first - 1, last).reduce((a, b) => a + b, 0);
  return {
    positions: p,
    expected: p.reduce((a, x, i) => a + (i + 1) * x, 0),
    // The highest position wins a tie, as in website.py.
    most_likely: p.indexOf(Math.max(...p)) + 1,
    zones: Object.fromEntries(zones.map((z) => [z.zone, sum(z.first, z.last)])),
  };
}

// Points each club (in scenarios.json's order) gains from the results set.
function pointsFromPicks(fixtures, picks, nClubs) {
  const points = new Array(nClubs).fill(0);
  fixtures.forEach((fixture, f) => {
    if (picks[f] < 0) return;
    points[fixture.home] += [3, 1, 0][picks[f]];
    points[fixture.away] += [0, 1, 3][picks[f]];
  });
  return points;
}

// The forecast in the shape heatmap() takes, with the scenario's chances as the "scenario"
// model and the chances with no results set as "baseline". Both are club-major arrays with
// clubs in scenarios.json's order. Each club's points include `extraPoints` from the results set.
function scenarioForecast(forecast, clubOrder, probabilities, baseline, extraPoints) {
  const n = clubOrder.length;
  const index = new Map(clubOrder.map((id, c) => [id, c]));
  return {
    zones: forecast.zones,
    clubs: forecast.clubs.map((club) => {
      const c = index.get(club.id);
      return {
        ...club,
        points: club.points + extraPoints[c],
        forecast: {
          scenario: forecastEntry(probabilities.subarray(c * n, (c + 1) * n), forecast.zones),
          baseline: forecastEntry(baseline.subarray(c * n, (c + 1) * n), forecast.zones),
        },
      };
    }),
  };
}

// A remaining fixture with a button for each outcome; pressing the pressed one clears it.
function pickRow(fixture, index, clubs, picks, onPick) {
  const home = clubs[fixture.home];
  const away = clubs[fixture.away];
  const buttons = OUTCOMES.map((label, outcome) =>
    el(
      "button",
      {
        type: "button",
        "aria-pressed": String(picks[index] === outcome),
      },
      el("span", {}, label),
      el("strong", {}, percent(fixture.p[outcome])),
      // Screen readers also hear whose win it is; the visible text stays first in the name.
      outcome === 1
        ? null
        : el("span", { class: "visually-hidden" }, `, ${outcome === 0 ? home.short : away.short} win`),
    ),
  );
  buttons.forEach((button, outcome) =>
    button.addEventListener("click", () => {
      const pick = picks[index] === outcome ? -1 : outcome;
      buttons.forEach((b, o) => b.setAttribute("aria-pressed", String(o === pick)));
      onPick(index, pick);
    }),
  );
  return el(
    "div",
    { class: "fixture" },
    el("span", { class: "when" }, shortDate(fixture.date)),
    el("span", { class: "side home" }, el("span", { class: "name" }, home.short), disc(home)),
    el("div", { class: "pick", role: "group", "aria-label": `${home.short} v ${away.short}` }, buttons),
    el("span", { class: "side away" }, disc(away), el("span", { class: "name" }, away.short)),
  );
}

function fixtureList(fixtures, clubs, picks, filter, onPick) {
  const shown = fixtures
    .map((fixture, index) => ({ fixture, index }))
    .filter(({ fixture, index }) =>
      filter === SET_ONLY
        ? picks[index] >= 0
        : !filter || clubs[fixture.home].id === filter || clubs[fixture.away].id === filter,
    );
  if (shown.length === 0) {
    return el("p", { class: "note" }, filter === SET_ONLY ? "No results set yet." : "No fixtures left.");
  }
  return el(
    "div",
    { class: "fixture-list" },
    shown.map(({ fixture, index }) => pickRow(fixture, index, clubs, picks, onPick)),
  );
}

function effectiveSeasons(ess) {
  return Math.round(ess).toLocaleString("en-NZ");
}

function scenarioStatus(result, setCount, evidence, nDraws) {
  const all = nDraws.toLocaleString("en-NZ");
  if (setCount === 0) return ["No results set, so this is M1's forecast replayed in your browser.", false];
  if (!evidence) {
    return [`Your results add their points and goals. Club ratings stay as they are, so all ${all} seasons count equally.`, false];
  }
  if (!result.evidence) {
    return [
      `Your results are so unlikely under M1 that only about ${effectiveSeasons(result.ess)} seasons' worth fit them, too few to update the ratings on. Showing points only instead.`,
      true,
    ];
  }
  const text = `Club ratings updated for your results. The chances rest on about ${effectiveSeasons(result.ess)} of the ${all} seasons.`;
  return result.ess < ROUGH_EFFECTIVE_SIZE
    ? [`${text} That's few enough to make them rougher than usual.`, true]
    : [text, false];
}

export async function scenarios(forecastUrl, scenariosUrl) {
  const [forecast, data] = await Promise.all([fetchJson(forecastUrl), fetchJson(scenariosUrl)]);
  const byId = new Map(forecast.clubs.map((c) => [c.id, c]));
  const clubs = data.clubs.map((id) => byId.get(id));
  const picks = new Int8Array(data.fixtures.length).fill(-1);
  let evidence = true;
  let filter = "";
  let baseline = null;
  let nDraws = 0;
  let busy = false;
  let queued = false;

  const summary = document.getElementById("scenario-summary");
  const status = document.getElementById("scenario-status");
  const table = document.getElementById("heatmap");
  const list = document.getElementById("fixtures");
  const setCount = () => picks.reduce((n, p) => n + (p >= 0), 0);

  const worker = new Worker(new URL("./scenario-worker.js", import.meta.url), { type: "module" });
  const run = () => {
    if (!baseline) return;
    if (busy) {
      queued = true;
      return;
    }
    busy = true;
    status.textContent = "Simulating…";
    worker.postMessage({ type: "run", fixed: Array.from(picks), evidence });
  };
  const show = (result) => {
    const [text, warn] = scenarioStatus(result, setCount(), evidence, nDraws);
    status.textContent = text;
    status.classList.toggle("warn", warn);
    const ess = evidence && result.evidence ? effectiveSeasons(result.ess) : effectiveSeasons(nDraws);
    summary.replaceChildren(
      el("div", { class: "tiles" }, tile("Results set", String(setCount())), tile("Seasons that count", ess)),
    );
    table.replaceChildren(
      heatmap(
        scenarioForecast(
          forecast,
          data.clubs,
          result.probabilities,
          baseline,
          pointsFromPicks(data.fixtures, picks, data.clubs.length),
        ),
        "scenario",
        {
          root: "../",
          baseline: "baseline",
          caption: "Chance of each club finishing in each position with your results, M1",
        },
      ),
    );
  };
  worker.addEventListener("message", ({ data: message }) => {
    if (message.type === "ready") {
      baseline = message.baseline;
      nDraws = message.nDraws;
      run();
    } else if (message.type === "result") {
      busy = false;
      if (queued) {
        queued = false;
        run();
      } else {
        show(message);
      }
    } else if (message.type === "error") {
      busy = false;
      status.textContent = `The simulation failed: ${message.message}`;
    }
  });
  worker.postMessage({ type: "load", scenarios: data, drawsUrl: new URL(data.draws, new URL(scenariosUrl, location.href)).href });

  const onPick = (index, pick) => {
    picks[index] = pick;
    run();
  };
  const renderList = () => list.replaceChildren(fixtureList(data.fixtures, clubs, picks, filter, onPick));

  const select = el(
    "select",
    { "aria-label": "Show fixtures for" },
    el("option", { value: "" }, "All clubs"),
    el("option", { value: SET_ONLY }, "Results you've set"),
    [...clubs].sort((a, b) => a.name.localeCompare(b.name)).map((c) => el("option", { value: c.id }, c.name)),
  );
  select.addEventListener("change", () => {
    filter = select.value;
    renderList();
  });
  const clear = el("button", { type: "button", class: "more" }, "Clear all");
  clear.addEventListener("click", () => {
    picks.fill(-1);
    renderList();
    run();
  });
  document.getElementById("fixture-tools").replaceChildren(select, clear);
  renderList();

  const note = document.getElementById("evidence-note");
  const evidenceToggle = toggle("Effect of a result", EVIDENCE, (id) => {
    evidence = id === "ratings";
    note.textContent = EVIDENCE.find((e) => e.id === id).note;
    run();
  });
  document.getElementById("evidence-toggle").replaceChildren(evidenceToggle.element);
  evidenceToggle.select(EVIDENCE[0].id);
}

// How it works page --------------------------------------------------------------------------

// Typeset the page's maths, which the build leaves as TeX in .math elements. KaTeX loads only
// on this page.
async function typesetMaths() {
  await import("../katex/katex.min.js");
  const katex = globalThis.katex;
  for (const node of document.querySelectorAll(".math")) {
    katex.render(node.textContent.trim(), node, {
      displayMode: node.classList.contains("block"),
      throwOnError: false,
    });
  }
}

// The Bayes update example: one club's scoring rate, with a gamma prior and Poisson goals.
const PRIOR_COLOUR = "#8a919c";
const DATA_COLOUR = "#6fa8dc";
const POSTERIOR_COLOUR = "#f5b83d";
// Rates shown on the curve chart; densities are computed further out so intervals stay right.
const RATE_SHOWN = 3.5;
const RATE_GRID = Array.from({ length: 1200 }, (_, i) => (i + 1) * 0.005);

// Natural log of the gamma function, by the Lanczos approximation (g = 7, nine terms).
const LANCZOS = [
  0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313,
  -176.61502916214059, 12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6,
  1.5056327351493116e-7,
];
function logGamma(x) {
  if (x < 0.5) return Math.log(Math.PI / Math.sin(Math.PI * x)) - logGamma(1 - x);
  const z = x - 1;
  const t = z + 7.5;
  let sum = LANCZOS[0];
  for (let i = 1; i < LANCZOS.length; i++) sum += LANCZOS[i] / (z + i);
  return 0.5 * Math.log(2 * Math.PI) + (z + 0.5) * Math.log(t) - t + Math.log(sum);
}

// The Gamma(shape, rate) density at each rate in RATE_GRID.
function gammaDensity(shape, rate) {
  const logScale = shape * Math.log(rate) - logGamma(shape);
  return RATE_GRID.map((x) => Math.exp(logScale + (shape - 1) * Math.log(x) - rate * x));
}

// The p quantile of a density on the evenly spaced RATE_GRID. Each grid point stands for
// the cell of width `step` around it; the quantile is interpolated within its cell.
function quantile(density, p) {
  const step = RATE_GRID[1] - RATE_GRID[0];
  const total = density.reduce((a, b) => a + b, 0);
  let cumulative = 0;
  for (let i = 0; i < RATE_GRID.length; i++) {
    const share = density[i] / total;
    if (cumulative + share >= p) return RATE_GRID[i] - step / 2 + ((p - cumulative) / share) * step;
    cumulative += share;
  }
  return RATE_GRID.at(-1);
}

// The 90% range: the 5% and 95% quantiles.
function interval(density) {
  return [quantile(density, 0.05), quantile(density, 0.95)];
}

// After n games with G goals, a Gamma(a, b) prior becomes Gamma(a + G, b + n).
function posterior(prior, goals, n) {
  const scored = goals.slice(0, n).reduce((a, b) => a + b, 0);
  return { shape: prior.shape + scored, rate: prior.rate + n, scored };
}

function rateSlider({ label, min, max, step, value, format }) {
  const input = el("input", { type: "range", min, max, step, value });
  const output = el("output", {}, format(Number(value)));
  input.addEventListener("input", () => {
    output.textContent = format(Number(input.value));
  });
  return { input, element: el("label", { class: "slider" }, el("span", {}, label), input, output) };
}

function curveChart(curves, seasonRate, width) {
  const shown = (curve) =>
    RATE_GRID.map((x, i) => ({ x, y: curve.density[i], name: curve.name })).filter(
      (d) => d.x <= RATE_SHOWN,
    );
  const peak = Math.max(...curves.filter((c) => c.scale).flatMap((c) => c.density));
  return plot({
    style: PLOT_STYLE,
    width,
    height: 270,
    marginLeft: 8,
    marginRight: 8,
    marginBottom: 44,
    ariaLabel: "Prior, data and posterior for the scoring rate",
    x: {
      domain: [0, RATE_SHOWN],
      label: "Goals per game",
      labelAnchor: "center",
      labelArrow: "none",
      labelOffset: 38,
    },
    y: { axis: null, domain: [0, peak * 1.12] },
    marks: [
      Plot.ruleX([seasonRate], { stroke: SOFT, strokeDasharray: "2,3", strokeOpacity: 0.7 }),
      Plot.text([seasonRate], {
        x: (d) => d,
        frameAnchor: "top",
        text: () => `Season rate ${seasonRate.toFixed(2)}`,
        dx: 6,
        textAnchor: "start",
        fill: SOFT,
        fontSize: 11,
      }),
      ...curves.map((curve) =>
        curve.fill
          ? Plot.areaY(shown(curve), { x: "x", y: "y", fill: curve.colour, fillOpacity: 0.18, clip: true })
          : null,
      ),
      ...curves.map((curve) =>
        Plot.lineY(shown(curve), {
          x: "x",
          y: "y",
          stroke: curve.colour,
          strokeWidth: curve.fill ? 2.5 : 1.75,
          strokeDasharray: curve.dash,
          clip: true,
        }),
      ),
    ],
  });
}

function seasonChart(prior, goals, n, seasonRate, width) {
  const path = goals.map((_, i) => i).concat(goals.length).map((games) => {
    const post = posterior(prior, goals, games);
    const [low, high] = interval(gammaDensity(post.shape, post.rate));
    return { games, mean: post.shape / post.rate, low, high, raw: games ? post.scored / games : null };
  });
  const current = path[n];
  return plot({
    style: PLOT_STYLE,
    width,
    height: 260,
    marginTop: 30,
    marginLeft: 36,
    marginRight: 8,
    marginBottom: 44,
    ariaLabel: "The estimate after each game of the season",
    ariaDescription: `After ${n} games the estimate is ${current.mean.toFixed(2)} goals a game.`,
    x: {
      domain: [0, goals.length],
      label: "Games seen",
      labelAnchor: "center",
      labelArrow: "none",
      labelOffset: 38,
    },
    y: { domain: [0, 3], label: "Goals per game", labelArrow: "none", ticks: 4, grid: true },
    marks: [
      Plot.ruleY([seasonRate], { stroke: SOFT, strokeDasharray: "2,3", strokeOpacity: 0.7 }),
      Plot.areaY(path, { x: "games", y1: "low", y2: "high", fill: POSTERIOR_COLOUR, fillOpacity: 0.18, curve: "step-after" }),
      Plot.lineY(path.filter((d) => d.raw !== null), { x: "games", y: "raw", stroke: DATA_COLOUR, strokeWidth: 1.5, curve: "step-after" }),
      Plot.lineY(path, { x: "games", y: "mean", stroke: POSTERIOR_COLOUR, strokeWidth: 2.5, curve: "step-after" }),
      Plot.ruleX([n], { stroke: "#eef0f3", strokeOpacity: 0.5 }),
      Plot.dot([current], { x: "games", y: "mean", r: 4, fill: POSTERIOR_COLOUR, stroke: BACKGROUND }),
    ],
  });
}

function legendKey(items) {
  return el(
    "div",
    { class: "chart-key" },
    items.map(([colour, text, dashed]) =>
      el("span", {}, el("i", { class: dashed ? "dashed" : "", style: { borderColor: colour } }), text),
    ),
  );
}

function bayesUpdate(container, example) {
  const goals = example.games.map((g) => g.goals);
  const seasonRate = goals.reduce((a, b) => a + b, 0) / goals.length;
  const defaults = { n: 10, mean: example.prior.shape / example.prior.rate, games: example.prior.rate };
  const plural = (count, word) => `${count} ${word}${count === 1 ? "" : "s"}`;

  const matches = rateSlider({ label: "Games seen", min: 0, max: goals.length, step: 1, value: defaults.n, format: (v) => v });
  const mean = rateSlider({ label: "Prior's best guess", min: 0.5, max: 2.5, step: "any", value: defaults.mean, format: (v) => `${v.toFixed(2)} a game` });
  const weight = rateSlider({ label: "Prior's weight", min: 1, max: 40, step: "any", value: defaults.games, format: (v) => `${v.toFixed(1)} games` });
  const reset = el("button", { type: "button", class: "more" }, "Reset to M1's prior");
  const readout = el("p", { class: "readout", "aria-live": "polite" });
  const curves = el("div");
  const season = el("div");

  const draw = () => {
    const n = Number(matches.input.value);
    const strength = Number(weight.input.value);
    const prior = { shape: Number(mean.input.value) * strength, rate: strength };
    const post = posterior(prior, goals, n);
    const postDensity = gammaDensity(post.shape, post.rate);
    const [low, high] = interval(postDensity);
    const width = container.clientWidth - 2;
    const shown = [
      { name: "Prior", colour: PRIOR_COLOUR, dash: "5,4", density: gammaDensity(prior.shape, prior.rate) },
      n > 0 && { name: "Data", colour: DATA_COLOUR, density: gammaDensity(post.scored + 1, n), scale: true },
      { name: "Posterior", colour: POSTERIOR_COLOUR, fill: true, density: postDensity, scale: true },
    ].filter(Boolean);
    curves.replaceChildren(curveChart(shown, seasonRate, width));
    season.replaceChildren(seasonChart(prior, goals, n, seasonRate, width));
    const latest = n ? example.games[n - 1] : null;
    readout.replaceChildren(
      n
        ? `After ${plural(n, "game")} (latest: ${latest.goals} ${latest.venue === "H" ? "v" : "at"} ${latest.opponent}), ${example.club} had scored ${plural(post.scored, "goal")}, ${(post.scored / n).toFixed(2)} a game. `
        : "Before the season, only the prior. ",
      el("strong", {}, `Estimate: ${(post.shape / post.rate).toFixed(2)} goals a game`),
      `, 90% range ${low.toFixed(2)} to ${high.toFixed(2)}.`,
    );
  };

  for (const slider of [matches, mean, weight]) slider.input.addEventListener("input", draw);
  reset.addEventListener("click", () => {
    for (const [slider, value] of [[matches, defaults.n], [mean, defaults.mean], [weight, defaults.games]]) {
      slider.input.value = value;
      slider.input.dispatchEvent(new Event("input"));
    }
  });

  container.replaceChildren(
    el("div", { class: "sliders" }, matches.element, mean.element, weight.element),
    readout,
    legendKey([
      [PRIOR_COLOUR, "Prior", true],
      [DATA_COLOUR, "Data alone"],
      [POSTERIOR_COLOUR, "Posterior"],
      [SOFT, `Rate over the whole season`, true],
    ]),
    curves,
    el("h3", { class: "chart-title" }, "The estimate, game by game"),
    season,
    el("figcaption", {}, `${example.club}, Championship ${example.season}. The shaded band is the posterior's 90% range; the blue line is goals per game so far.`, " ", reset),
  );
  draw();
}

// The sampler example: a Metropolis sampler on the Bayes example's posterior after
// SAMPLER_GAMES games, where the exact answer is known. The chain starts far from the
// posterior so that warm-up has something to do.
const SAMPLER_GAMES = 10;
const SAMPLER_START = 2.4;
const SAMPLER_WARMUP = 200;
const SAMPLER_KEPT = 5000;
const SAMPLER_PER_FRAME = 6;
// Rates shown on the histogram, and on the chain's chart, which leaves room above the start
// for proposals.
const SAMPLER_SHOWN = 2.5;
const SAMPLER_TRACE_TOP = 3;
const SAMPLER_BIN = 0.05;
// Recomputing the effective sample size is quadratic in the worst case, so while the chain
// runs it is refreshed at most this often (milliseconds).
const ESS_REFRESH = 250;
const STEP_SIZES = [
  { id: "small", label: "Small", size: 0.02 },
  { id: "medium", label: "Medium", size: 0.3 },
  { id: "large", label: "Large", size: 3 },
];

// A standard normal draw, by the Box-Muller transform.
function standardNormal() {
  return Math.sqrt(-2 * Math.log(1 - Math.random())) * Math.cos(2 * Math.PI * Math.random());
}

// How many independent draws a chain's correlated draws are worth: the chain's length
// divided by its autocorrelation time, which sums the autocorrelations in pairs until a
// pair is no longer positive (Geyer's initial positive sequence).
function effectiveSize(draws) {
  const n = draws.length;
  const mean = draws.reduce((a, b) => a + b, 0) / n;
  const centred = draws.map((d) => d - mean);
  const variance = centred.reduce((a, c) => a + c * c, 0) / n;
  if (n < 4) return n;
  if (variance === 0) return 1;
  const autocorrelation = (lag) => {
    let sum = 0;
    for (let t = 0; t + lag < n; t++) sum += centred[t] * centred[t + lag];
    return sum / (n * variance);
  };
  let time = -1;
  for (let k = 0; 2 * k + 1 < n; k++) {
    const pair = autocorrelation(2 * k) + autocorrelation(2 * k + 1);
    if (pair <= 0) break;
    time += 2 * pair;
  }
  return Math.min(n, n / time);
}

function traceChart(chain, proposal, width) {
  const points = chain.map((value, i) => ({ i, value }));
  return plot({
    style: PLOT_STYLE,
    width,
    height: 220,
    marginTop: 26,
    marginLeft: 36,
    marginRight: 18,
    marginBottom: 44,
    ariaLabel: "The chain's value at each iteration",
    x: {
      domain: [0, Math.max(300, chain.length - 1)],
      label: "Iteration",
      labelAnchor: "center",
      labelArrow: "none",
      labelOffset: 38,
    },
    y: { domain: [0, SAMPLER_TRACE_TOP], label: "Goals per game", labelArrow: "none", ticks: 6, grid: true },
    marks: [
      Plot.ruleX([SAMPLER_WARMUP], { stroke: SOFT, strokeDasharray: "2,3", strokeOpacity: 0.7 }),
      Plot.text([SAMPLER_WARMUP], {
        x: (d) => d,
        frameAnchor: "bottom",
        text: () => "Warm-up ends",
        dx: 5,
        dy: -6,
        textAnchor: "start",
        fill: SOFT,
        fontSize: 11,
      }),
      Plot.lineY(points.slice(0, SAMPLER_WARMUP + 1), { x: "i", y: "value", stroke: PRIOR_COLOUR, strokeWidth: 1.25 }),
      Plot.lineY(points.slice(SAMPLER_WARMUP), { x: "i", y: "value", stroke: POSTERIOR_COLOUR, strokeWidth: 1 }),
      proposal
        ? Plot.dot([proposal], {
            x: "i",
            y: "to",
            r: 4.5,
            stroke: DATA_COLOUR,
            strokeWidth: 2,
            fill: proposal.moved ? DATA_COLOUR : "none",
            clip: true,
          })
        : null,
    ],
  });
}

function histogramChart(kept, exact, width) {
  const bins = Array.from({ length: Math.round(SAMPLER_SHOWN / SAMPLER_BIN) }, (_, i) => ({
    x1: i * SAMPLER_BIN,
    x2: (i + 1) * SAMPLER_BIN,
    count: 0,
  }));
  for (const value of kept) {
    const bin = bins[Math.floor(value / SAMPLER_BIN)];
    if (bin) bin.count += 1;
  }
  for (const bin of bins) bin.density = kept.length ? bin.count / (kept.length * SAMPLER_BIN) : 0;
  const curve = RATE_GRID.map((x, i) => ({ x, y: exact[i] })).filter((d) => d.x <= SAMPLER_SHOWN);
  const peak = Math.max(...curve.map((d) => d.y), ...bins.map((b) => b.density));
  return plot({
    style: PLOT_STYLE,
    width,
    height: 220,
    marginLeft: 8,
    marginRight: 8,
    marginBottom: 44,
    ariaLabel: "Histogram of the kept draws against the exact posterior",
    x: {
      domain: [0, SAMPLER_SHOWN],
      label: "Goals per game",
      labelAnchor: "center",
      labelArrow: "none",
      labelOffset: 38,
    },
    y: { axis: null, domain: [0, peak * 1.08] },
    marks: [
      Plot.rectY(bins, { x1: "x1", x2: "x2", y: "density", fill: POSTERIOR_COLOUR, fillOpacity: 0.55, insetLeft: 0.5, insetRight: 0.5 }),
      Plot.lineY(curve, { x: "x", y: "y", stroke: SOFT, strokeWidth: 2 }),
    ],
  });
}

function samplerDemo(container, example) {
  const goals = example.games.map((g) => g.goals);
  const target = posterior(example.prior, goals, SAMPLER_GAMES);
  const exact = gammaDensity(target.shape, target.rate);
  const [exactLow, exactHigh] = interval(exact);
  const logDensity = (x) => (x > 0 ? (target.shape - 1) * Math.log(x) - target.rate * x : -Infinity);
  const total = SAMPLER_WARMUP + SAMPLER_KEPT;
  const rate = (x) => x.toFixed(2);

  let stepSize;
  let chain;
  let moves;
  let proposal;
  let ess;
  let essTime;
  let playing = false;
  let frame;

  const play = el("button", { type: "button", class: "more" }, "Play");
  const step = el("button", { type: "button", class: "more" }, "One step");
  const reset = el("button", { type: "button", class: "more" }, "Reset");
  const readout = el("p", { class: "readout", "aria-live": "polite" });
  const trace = el("div");
  const histogram = el("div");
  const finished = () => chain.length - 1 >= total;

  // One Metropolis iteration: propose a nearby value and move there with chance equal to
  // its plausibility relative to the current value (always, if it is more plausible).
  const advance = () => {
    const from = chain.at(-1);
    const to = from + stepSize * standardNormal();
    const ratio = Math.exp(logDensity(to) - logDensity(from));
    const moved = Math.random() < ratio;
    if (moved) moves += 1;
    chain.push(moved ? to : from);
    return { i: chain.length - 1, from, to, ratio, moved };
  };

  const describeProposal = ({ from, to, ratio, moved }) => {
    if (to <= 0) return `Proposed ${rate(to)}, an impossible rate, so the chain stayed at ${rate(from)}. `;
    if (ratio >= 1) return `Proposed ${rate(to)} from ${rate(from)}. It's more plausible, so the chain moved. `;
    const chance = ratio < 0.005 ? "less than 1%" : percent(ratio);
    return `Proposed ${rate(to)} from ${rate(from)}. It's ${chance} as plausible, so the chain moves there ${chance} of the time. This time it ${moved ? "moved" : "stayed"}. `;
  };

  const describe = () => {
    const iterations = chain.length - 1;
    const parts = proposal ? [describeProposal(proposal)] : [];
    if (iterations === 0) {
      parts.push(`The chain starts at ${rate(SAMPLER_START)} goals a game.`);
    } else if (iterations <= SAMPLER_WARMUP) {
      parts.push(`Warm-up: ${iterations} of ${SAMPLER_WARMUP} iterations, now at ${rate(chain.at(-1))} goals a game.`);
    } else {
      const kept = chain.slice(SAMPLER_WARMUP + 1);
      const sorted = kept.toSorted((a, b) => a - b);
      const at = (p) => sorted[Math.min(sorted.length - 1, Math.floor(p * sorted.length))];
      const mean = kept.reduce((a, b) => a + b, 0) / kept.length;
      parts.push(
        `${kept.length.toLocaleString("en-NZ")} draws kept, worth about ${Math.round(ess).toLocaleString("en-NZ")} independent ones. `,
        el("strong", {}, `Mean ${rate(mean)} goals a game`),
        `, 90% range ${rate(at(0.05))} to ${rate(at(0.95))}. Exact: ${rate(target.shape / target.rate)}, ${rate(exactLow)} to ${rate(exactHigh)}.`,
      );
    }
    if (iterations > 0) parts.push(` The chain moved on ${percent(moves / iterations)} of iterations.`);
    return parts;
  };

  const render = () => {
    const kept = chain.slice(SAMPLER_WARMUP + 1);
    const now = performance.now();
    if (kept.length && (!playing || finished() || now - essTime > ESS_REFRESH)) {
      ess = effectiveSize(kept);
      essTime = now;
    }
    const width = container.clientWidth - 2;
    trace.replaceChildren(traceChart(chain, proposal, width));
    histogram.replaceChildren(histogramChart(kept, exact, width));
    readout.replaceChildren(...describe());
  };

  const pause = () => {
    playing = false;
    cancelAnimationFrame(frame);
    play.textContent = "Play";
    readout.setAttribute("aria-live", "polite");
  };

  const restart = () => {
    chain = [SAMPLER_START];
    moves = 0;
    proposal = null;
    ess = 0;
    essTime = 0;
    render();
  };

  const tick = () => {
    for (let k = 0; k < SAMPLER_PER_FRAME && !finished(); k++) advance();
    if (finished()) pause();
    render();
    if (playing) frame = requestAnimationFrame(tick);
  };

  const start = () => {
    if (finished()) restart();
    proposal = null;
    playing = true;
    play.textContent = "Pause";
    // The readout changes every frame while the chain runs; announce it only when paused.
    readout.setAttribute("aria-live", "off");
    frame = requestAnimationFrame(tick);
  };

  const sizes = toggle("Step size", STEP_SIZES, (id) => {
    const wasPlaying = playing;
    pause();
    stepSize = STEP_SIZES.find((s) => s.id === id).size;
    restart();
    if (wasPlaying) start();
  });

  play.addEventListener("click", () => (playing ? pause() : start()));
  step.addEventListener("click", () => {
    pause();
    if (finished()) restart();
    proposal = advance();
    render();
  });
  reset.addEventListener("click", () => {
    pause();
    restart();
  });

  container.replaceChildren(
    el(
      "div",
      { class: "sampler-controls" },
      el("div", { class: "control" }, el("span", {}, "Step size"), sizes.element),
      el("div", { class: "buttons" }, play, step, reset),
    ),
    readout,
    legendKey([
      [PRIOR_COLOUR, "Warm-up"],
      [POSTERIOR_COLOUR, "Kept draws"],
      [SOFT, "Exact posterior"],
    ]),
    el("h3", { class: "chart-title" }, "The chain"),
    trace,
    el("h3", { class: "chart-title" }, "The kept draws"),
    histogram,
    el(
      "figcaption",
      {},
      `A Metropolis sampler on ${example.club}'s scoring rate after their first ${SAMPLER_GAMES} games of ${example.season}, with M1's prior. ${SAMPLER_KEPT.toLocaleString("en-NZ")} draws are kept after ${SAMPLER_WARMUP} warm-up iterations.`,
    ),
  );
  sizes.select(STEP_SIZES[1].id);
}

// Model log ----------------------------------------------------------------------------------

// The models the live scorecard charts: label, colour and whether the line is dashed. M0 is
// the baseline, so it's grey; the closing odds are dashed as well as blue.
const LOG_SERIES = {
  m0: ["M0", "#8a919c", false],
  m1: ["M1", ZONE_COLOUR.automatic_promotion, false],
  m2: ["M2", ZONE_COLOUR.relegation, false],
  closing_odds: ["Closing odds", ZONE_COLOUR.play_offs, true],
};

function chance(p) {
  return `${(p * 100).toFixed(1)}%`;
}

// Each model's running chance given to what happened, through the season so far.
function liveChart(live, width) {
  const series = Object.entries(LOG_SERIES).map(([id, [label, colour, dashed]]) => ({
    label,
    colour,
    dashed,
    points: live.running.filter((r) => r.model === id),
  }));
  // One row per point reached, with every model's score, for the hover readout.
  const byMatchday = series[0].points.map((point, i) => ({
    matchday: point.matchday,
    text: [
      `After matchday ${Math.floor(point.matchday)}`,
      ...series.map((s) => `${s.label}: ${chance(s.points[i].chance)}`),
    ].join("\n"),
  }));
  const values = live.running.map((r) => r.chance);
  const pad = 0.005;
  const chart = plot({
    style: PLOT_STYLE,
    width,
    height: 300,
    marginTop: 12,
    marginLeft: 52,
    marginRight: 12,
    marginBottom: 40,
    x: matchdayAxis(live.matchdays),
    y: {
      domain: [Math.min(...values) - pad, Math.max(...values) + pad],
      ticks: 5,
      tickFormat: (d) => `${(d * 100).toFixed(0)}%`,
      grid: true,
      label: null,
    },
    marks: [
      ...series.map((s) =>
        Plot.lineY(s.points, {
          x: "matchday",
          y: "chance",
          stroke: s.colour,
          strokeWidth: 2,
          strokeDasharray: s.dashed ? "5,4" : null,
        }),
      ),
      Plot.ruleX(byMatchday, Plot.pointerX({ x: "matchday", stroke: "#6b7280" })),
      Plot.tip(
        byMatchday,
        Plot.pointerX({
          x: "matchday",
          frameAnchor: "top",
          title: "text",
          fill: BACKGROUND,
          stroke: "#3a4049",
        }),
      ),
    ],
  });
  const latest = series.map((s) => `${s.label} ${chance(s.points.at(-1)?.chance ?? NaN)}`).join(", ");
  chart.setAttribute("role", "img");
  chart.setAttribute(
    "aria-label",
    `Chance each model gave to what happened, running average after each matchday. Latest: ${latest}.`,
  );
  return el(
    "div",
    {},
    legendKey(series.map((s) => [s.colour, s.label, s.dashed])),
    chart,
  );
}

export async function modelLog(dataUrl) {
  const container = document.getElementById("live-chart");
  if (!container) return;
  const data = await fetchJson(dataUrl);
  container.replaceChildren(liveChart(data.live, container.clientWidth - 42));
}

export async function howItWorks(dataUrl) {
  const [example] = await Promise.all([fetchJson(dataUrl), typesetMaths()]);
  bayesUpdate(document.getElementById("bayes-update"), example);
  samplerDemo(document.getElementById("sampler"), example);
}
