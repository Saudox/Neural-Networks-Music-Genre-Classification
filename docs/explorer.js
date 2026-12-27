// Counts out of 150 validation clips, from the two tables in experiments.md.
// Initial: rate, batch, patience, then correct at 32, 64 and 128 units.
// Tuning: rate, units, then correct at L2 strengths 0, 0.001 and 0.003.
const initial = [
  [0.01, 16, 12, 114, 111, 119],
  [0.01, 16, 24, 114, 111, 119],
  [0.01, 32, 12, 112, 111, 119],
  [0.01, 32, 24, 112, 111, 119],
  [0.03, 16, 12, 114, 110, 120],
  [0.03, 16, 24, 114, 110, 120],
  [0.03, 32, 12, 115, 111, 117],
  [0.03, 32, 24, 115, 111, 117],
];
const tuning = [
  [0.02, 128, 116, 118, 119],
  [0.02, 256, 121, 121, 123],
  [0.03, 128, 120, 120, 118],
  [0.03, 256, 121, 120, 125],
  [0.04, 128, 118, 121, 120],
  [0.04, 256, 123, 124, 124],
  [0.05, 128, 119, 118, 121],
  [0.05, 256, 122, 123, 126],
];

const grid = document.querySelector("#grid");
const detail = document.querySelector("#detail");
const first = document.querySelector("#first");
const second = document.querySelector("#second");

function choose(button, {rate, batch, units, patience, l2, correct}) {
  grid.querySelector('[aria-pressed="true"]')?.setAttribute("aria-pressed", "false");
  button.setAttribute("aria-pressed", "true");
  const settings = [["Learning rate", rate], ["Hidden units", units], ["L2 penalty", l2],
                    ["Batch size", batch], ["Patience", patience]];
  detail.innerHTML = `
    <div class="label">${correct === 126 ? "Best validation run" : "Selected run"}</div>
    <strong>${button.textContent}</strong>
    <div class="count">${correct} / 150 correct · ${150 - correct} missed</div>
    <dl>${settings.map(([key, value]) => `<div><dt>${key}</dt><dd>${value}</dd></div>`).join("")}</dl>`;
}

function render(isTuning) {
  first.setAttribute("aria-pressed", String(!isTuning));
  second.setAttribute("aria-pressed", String(isTuning));
  const rows = isTuning ? tuning : initial;
  const headers = isTuning ? ["Rate", "Units", "L2 = 0", "0.001", "0.003"]
                           : ["Rate", "Batch", "Patience", "32 units", "64 units", "128 units"];
  const label = isTuning ? "L2 tuning with batch size 16 and patience 12"
                         : "Initial search without L2.";
  grid.innerHTML = `<table aria-label="${label}"><thead><tr>
    ${headers.map(title => `<th scope="col">${title}</th>`).join("")}
    </tr></thead><tbody></tbody></table>`;
  const body = grid.querySelector("tbody");
  let best = -1;
  let highlight;
  for (const row of rows) {
    const tr = body.insertRow();
    for (const value of row.slice(0, -3)) {
      const th = document.createElement("th");
      th.scope = "row";
      th.textContent = value;
      tr.append(th);
    }
    row.slice(-3).forEach((correct, col) => {
      const rate = row[0];
      const batch = isTuning ? 16 : row[1];
      const patience = isTuning ? 12 : row[2];
      const units = isTuning ? row[1] : [32, 64, 128][col];
      const l2 = isTuning ? [0, 0.001, 0.003][col] : 0;
      const button = document.createElement("button");
      button.textContent = Number((correct / 1.5).toFixed(2)) + "%";
      button.setAttribute("aria-pressed", "false");
      button.setAttribute("aria-label",
        `${button.textContent}, rate ${rate}, ${units} units, L2 ${l2}, batch ${batch}, patience ${patience}`);
      button.style.setProperty("--color", `hsl(151 47% ${13 + (correct - 110) * 1.25}%)`);
      button.onclick = () => choose(button, {rate, batch, units, patience, l2, correct});
      tr.insertCell().append(button);
      if (correct > best) {
        best = correct;
        highlight = button;
      }
    });
  }
  highlight.click();
}

first.onclick = () => render(false);
second.onclick = () => render(true);
render(true);
