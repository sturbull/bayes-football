// The interactive parts of the forecast site. Each page's template calls one entry point,
// home() or club(), which fetches the site's JSON data and draws into the page's containers.
// Static text (headings, the club header, legends) is rendered at build time by
// src/bayes_football/website.py.
//
// d3 and Observable Plot are pinned copies in this folder (see LICENSE-*.txt). They are UMD
// builds, so importing them for their side effects defines globalThis.d3 and globalThis.Plot.
import "./d3.min.js";
import "./plot.umd.min.js";

const Plot = globalThis.Plot;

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

// Home page --------------------------------------------------------------------------------

// A two-button switch between models; calls onChange with the selected model's id.
function modelToggle(onChange) {
  const buttons = MODELS.map((model) =>
    el("button", { type: "button", "data-model": model.id }, model.label),
  );
  const select = (id) => {
    for (const button of buttons) {
      button.setAttribute("aria-pressed", String(button.dataset.model === id));
    }
    onChange(id);
  };
  for (const button of buttons) {
    button.addEventListener("click", () => select(button.dataset.model));
  }
  return {
    element: el("div", { class: "toggle", role: "group", "aria-label": "Model" }, buttons),
    select,
  };
}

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
const CELL_TEXT = "#d6dae0";

// Grey for most rows; the hovered or focused row takes the club's colour. The number
// is dark or light, whichever contrasts more with the cell as it shows on the page.
function paintCell(cell, p, colour) {
  const alpha = p > 0 ? Math.min(0.92, Math.sqrt(p) * 1.35) : 0;
  const fill = colour || CELL_GREY;
  cell.style.background = rgba(fill, alpha);
  const dark = channels(BACKGROUND);
  const shown = channels(fill).map((c, i) => alpha * c + (1 - alpha) * dark[i]);
  cell.style.color = contrast(shown, dark) > contrast(shown, channels(CELL_TEXT)) ? BACKGROUND : CELL_TEXT;
}

// The position heatmap: one row per club, ordered by expected finish under `model`.
function heatmap(forecast, model) {
  const positions = forecast.clubs[0].forecast[model].positions.length;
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
    el("th", { scope: "col", class: "num", style: { width: "4.4%" } }, "Exp."),
    Array.from({ length: positions }, (_, i) => {
      const place = i + 1;
      const z = markedZone(forecast, place);
      const classes = [z ? ZONE_CLASS[z.zone] : "", starts.has(place) ? "zone-start" : ""];
      return el(
        "th",
        { scope: "col", class: classes.join(" ").trim() || null, style: { width: `${57.6 / positions}%` } },
        place,
      );
    }),
    columns.map(([, label], i) =>
      el(
        "th",
        { scope: "col", class: `num${i === 0 ? " zone-start" : ""}`, style: { width: "4.5%" } },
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
    const name = el("a", { href: `clubs/${club.id}.html` }, club.short);
    const row = el(
      "tr",
      {},
      el("td", { class: "rank" }, index + 1),
      el("th", { scope: "row", class: "club" }, el("div", { class: "club-cell" }, disc(club), name)),
      el("td", { class: "num", style: { color: SOFT } }, club.points),
      el("td", { class: "num", style: { fontWeight: 600 } }, ordinal(Math.round(f.expected))),
      cells,
      columns.map(([id], i) =>
        el("td", { class: `num${i === 0 ? " zone-start" : ""}` }, percent(f.zones[id] ?? 0)),
      ),
    );
    const paint = (colour) => {
      f.positions.forEach((p, i) => paintCell(cells[i], p, colour));
      row.style.background = colour ? rgba(colour, 0.08) : "";
    };
    row.addEventListener("mouseenter", () => paint(club.colour));
    row.addEventListener("mouseleave", () => paint(null));
    name.addEventListener("focus", () => paint(club.colour));
    name.addEventListener("blur", () => paint(null));
    paint(null);
    body.append(row);
  });

  const label = MODELS.find((m) => m.id === model).label;
  return el(
    "div",
    { class: "table-scroll" },
    el(
      "table",
      { class: "heatmap" },
      el("caption", { class: "visually-hidden" }, `Chance of each club finishing in each position, ${label}`),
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
  const toggle = modelToggle((model) => {
    summary.replaceChildren(summaryTiles(forecast, model));
    note.textContent = MODELS.find((m) => m.id === model).note;
    table.replaceChildren(heatmap(forecast, model));
  });
  document.getElementById("model-toggle").replaceChildren(toggle.element);
  toggle.select(MODELS[0].id);
}

// Club page --------------------------------------------------------------------------------

function positionChart(club, forecast) {
  const data = club.forecast.m1.positions.map((p, i) => ({ position: i + 1, p }));
  const mostLikely = data.reduce((best, d) => (d.p > best.p ? d : best));
  const zoneColour = (place) => {
    const z = markedZone(forecast, place);
    return z ? ZONE_COLOUR[z.zone] : "#3a404a";
  };
  return Plot.plot({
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
  return Plot.plot({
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
  document
    .getElementById("results")
    .replaceChildren(expandable(details.results[clubId], 6, resultRow(names)));
  document
    .getElementById("fixtures")
    .replaceChildren(expandable(details.fixtures[clubId], 6, fixtureRow(names)));
}
