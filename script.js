const candidates = [
  { kepid: "KIC 11442793", planet: true, probability: 94.8, period: "14.449 d", duration: "3.62 hr", depth: "0.081%", epoch: "2455017.2", view: "planet" },
  { kepid: "KIC 11709124", planet: true, probability: 89.6, period: "8.719 d", duration: "2.41 hr", depth: "0.064%", epoch: "2454971.8", view: "planet" },
  { kepid: "KIC 4466677", planet: false, probability: 28.3, period: "2.204 d", duration: "4.18 hr", depth: "0.42%", epoch: "2455008.4", view: "binary" },
  { kepid: "KIC 9701478", planet: true, probability: 81.2, period: "21.066 d", duration: "5.04 hr", depth: "0.112%", epoch: "2454962.1", view: "planet" },
  { kepid: "KIC 5357901", planet: false, probability: 19.7, period: "1.487 d", duration: "2.09 hr", depth: "0.58%", epoch: "2454994.3", view: "binary" },
  { kepid: "KIC 8194513", planet: false, probability: 34.1, period: "11.840 d", duration: "6.77 hr", depth: "0.19%", epoch: "2455021.6", view: "noise" }
];

let activeCandidate = candidates[0];
let activeView = "local";

const $ = (selector) => document.querySelector(selector);
const $$ = (selector) => [...document.querySelectorAll(selector)];

function seededNoise(index, seed = 1) {
  const x = Math.sin(index * 12.9898 + seed * 78.233) * 43758.5453;
  return (x - Math.floor(x)) - 0.5;
}

function makeLocalData(candidate) {
  const points = [];
  const binary = candidate.view === "binary";
  const noise = candidate.view === "noise";
  for (let i = 0; i <= 100; i++) {
    const x = i / 100;
    let phase = (x - 0.5) * 8;
    let flux = 0.998 + seededNoise(i, 3) * (binary ? 0.008 : 0.004);
    const halfWidth = binary ? 0.78 : 0.48;
    if (Math.abs(phase) < halfWidth) {
      const curve = 1 - Math.abs(phase) / halfWidth;
      flux = 1 - (binary ? 0.058 : 0.04) * curve ** 1.7;
    }
    if (binary && i > 49 && i < 53) flux -= 0.018;
    if (noise) flux -= 0.009 * Math.sin(i * 0.18);
    points.push({ x: phase, y: flux });
  }
  return points;
}

function makeGlobalData(candidate) {
  const points = [];
  const binary = candidate.view === "binary";
  for (let i = 0; i <= 160; i++) {
    const phase = (i / 160 - 0.5) * 15;
    let flux = 1 + seededNoise(i, 8) * 0.0025 + 0.0008 * Math.sin(i * 0.12);
    if (Math.abs(phase) < 0.42) flux -= binary ? 0.055 : 0.038;
    if (binary && Math.abs(phase - 7.15) < 0.38) flux -= 0.019;
    points.push({ x: phase, y: flux });
  }
  return points;
}

function renderChart() {
  const svg = $("#lightCurve");
  const width = 760;
  const height = 300;
  const margin = { left: 48, right: 15, top: 18, bottom: 38 };
  const plotW = width - margin.left - margin.right;
  const plotH = height - margin.top - margin.bottom;
  const data = activeView === "local" ? makeLocalData(activeCandidate) : makeGlobalData(activeCandidate);
  const xMin = activeView === "local" ? -4 : -7.5;
  const xMax = activeView === "local" ? 4 : 7.5;
  const yMin = activeCandidate.view === "binary" ? 0.91 : 0.94;
  const yMax = 1.012;
  const sx = (x) => margin.left + ((x - xMin) / (xMax - xMin)) * plotW;
  const sy = (y) => margin.top + ((yMax - y) / (yMax - yMin)) * plotH;

  let html = "";
  for (let i = 0; i <= 5; i++) {
    const y = margin.top + (plotH / 5) * i;
    html += `<line class="chart-grid" x1="${margin.left}" y1="${y}" x2="${width - margin.right}" y2="${y}"/>`;
  }
  for (let i = 0; i <= 6; i++) {
    const x = margin.left + (plotW / 6) * i;
    html += `<line class="chart-grid" x1="${x}" y1="${margin.top}" x2="${x}" y2="${height - margin.bottom}"/>`;
  }
  html += `<line class="chart-axis" x1="${margin.left}" y1="${height - margin.bottom}" x2="${width - margin.right}" y2="${height - margin.bottom}"/>`;
  html += `<line class="chart-axis" x1="${margin.left}" y1="${margin.top}" x2="${margin.left}" y2="${height - margin.bottom}"/>`;

  for (let i = 0; i <= 4; i++) {
    const val = yMax - (yMax - yMin) * (i / 4);
    const y = sy(val);
    html += `<text class="chart-label" x="${margin.left - 9}" y="${y + 3}" text-anchor="end">${val.toFixed(2)}</text>`;
  }
  for (let i = 0; i <= 4; i++) {
    const val = xMin + (xMax - xMin) * (i / 4);
    const x = sx(val);
    html += `<text class="chart-label" x="${x}" y="${height - 12}" text-anchor="middle">${activeView === "local" ? val.toFixed(0) : val.toFixed(1)}</text>`;
  }

  const transitWidth = activeView === "local" ? 0.48 : 0.42;
  html += `<rect class="chart-transit" x="${sx(-transitWidth)}" y="${margin.top}" width="${sx(transitWidth) - sx(-transitWidth)}" height="${plotH}"/>`;
  html += `<line class="chart-crosshair" x1="${sx(0)}" y1="${margin.top}" x2="${sx(0)}" y2="${height - margin.bottom}"/>`;

  const path = data.map((d, i) => `${i ? "L" : "M"} ${sx(d.x).toFixed(2)} ${sy(d.y).toFixed(2)}`).join(" ");
  const area = `${path} L ${sx(data[data.length - 1].x)} ${height - margin.bottom} L ${sx(data[0].x)} ${height - margin.bottom} Z`;
  html += `<path class="chart-area" d="${area}"/>`;
  html += `<path class="chart-line" d="${path}"/>`;
  const deepest = data.reduce((a, b) => b.y < a.y ? b : a);
  html += `<circle class="chart-point" cx="${sx(deepest.x)}" cy="${sy(deepest.y)}" r="4"/>`;
  svg.innerHTML = html;

  $("#phaseLabel").textContent = activeView === "local" ? "−4 days → +4 days" : "−7.5 d → +7.5 d";
  $("#chartYLabel").textContent = activeView === "local" ? "Relative flux" : "Normalized flux";
}

function selectCandidate(candidate) {
  activeCandidate = candidate;
  $("#candidateName").innerHTML = `${candidate.kepid} <span>•</span>`;
  $("#probabilityValue").textContent = candidate.probability.toFixed(1);
  $("#probabilityBar").style.width = `${candidate.probability}%`;
  $("#confidenceChip").textContent = candidate.probability > 80 ? "HIGH" : candidate.probability > 45 ? "MEDIUM" : "LOW";
  $("#detailPeriod").textContent = candidate.period;
  $("#detailDuration").textContent = candidate.duration;
  $("#detailDepth").textContent = candidate.depth;
  $("#detailEpoch").textContent = candidate.epoch;
  $("#periodLabel").textContent = candidate.period;
  $("#depthLabel").textContent = candidate.depth;

  const badge = $("#planetBadge");
  badge.classList.toggle("false", !candidate.planet);
  badge.querySelector("strong").textContent = candidate.planet ? "PLANET" : "FALSE POSITIVE";
  renderChart();
}

function renderCatalog() {
  $("#catalogBody").innerHTML = candidates.map((candidate, index) => `
    <tr>
      <td class="table-star">${candidate.kepid}</td>
      <td>${candidate.period}</td>
      <td>${candidate.duration}</td>
      <td>${candidate.depth}</td>
      <td class="table-class ${candidate.planet ? "" : "false"}">${candidate.planet ? "PLANET" : "FALSE POSITIVE"}</td>
      <td>${candidate.probability.toFixed(1)}%</td>
      <td><button class="table-action" type="button" data-candidate="${index}">ANALYZE</button></td>
    </tr>
  `).join("");
  $$(".table-action").forEach(button => {
    button.addEventListener("click", () => {
      selectCandidate(candidates[Number(button.dataset.candidate)]);
      showSection("finder");
    });
  });
}

function showSection(section) {
  $$(".nav-item").forEach(item => item.classList.toggle("active", item.dataset.section === section));
  $$(".page-section").forEach(panel => panel.classList.remove("active"));
  $(`#${section}Section`).classList.add("active");
}

$$(".nav-item").forEach(item => item.addEventListener("click", () => showSection(item.dataset.section)));
$("#catalogButton").addEventListener("click", () => showSection("catalog"));

$$(".view-tab").forEach(tab => {
  tab.addEventListener("click", () => {
    $$(".view-tab").forEach(item => item.classList.remove("active"));
    tab.classList.add("active");
    activeView = tab.dataset.view;
    renderChart();
  });
});

function analyzeSearch() {
  const query = $("#starSearch").value.trim().toUpperCase();
  const found = candidates.find(candidate => candidate.kepid.toUpperCase().includes(query.replace(/KIC\s*/i, "")));
  const candidate = found || candidates[Math.abs([...query].reduce((sum, char) => sum + char.charCodeAt(0), 0)) % candidates.length];
  selectCandidate(candidate);
  $("#candidateName").animate([{ opacity:.35, transform:"translateY(4px)" }, { opacity:1, transform:"translateY(0)" }], { duration:350 });
}

$("#analyzeButton").addEventListener("click", analyzeSearch);
$("#starSearch").addEventListener("keydown", event => {
  if (event.key === "Enter") analyzeSearch();
});

$("#themeButton").addEventListener("click", () => document.body.classList.toggle("light-mode"));
$("#methodButton").addEventListener("click", () => $("#methodDialog").showModal());
$("#dialogClose").addEventListener("click", () => $("#methodDialog").close());
$("#methodDialog").addEventListener("click", event => {
  if (event.target === $("#methodDialog")) $("#methodDialog").close();
});

renderCatalog();
selectCandidate(activeCandidate);

fetch("./outputs/metrics.json")
  .then(response => response.ok ? response.json() : null)
  .then(metrics => {
    if (!metrics) return;
    $("#heroAuc").textContent = metrics.auc.toFixed(3);
    $("#heroSplit").textContent = `${metrics.test_rows.toLocaleString()} held-out signals`;
    $("#metricAuc").textContent = metrics.auc.toFixed(3);
    $("#metricPrecision").textContent = `${(metrics.precision * 100).toFixed(1)}%`;
    $("#metricRecall").textContent = `${(metrics.recall * 100).toFixed(1)}%`;
  })
  .catch(() => {});
