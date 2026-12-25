const $ = (selector) => document.querySelector(selector);
const clamp = (value, min = 0, max = 1) => Math.max(min, Math.min(max, value));
const mix = (a, b, amount) => a + (b - a) * amount;
const ease = (start, end, value) => {
  const t = clamp((value - start) / (end - start));
  return t * t * (3 - 2 * t);
};
const tau = Math.PI * 2;
const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");
const journey = $(".journey");
const landscape = $(".landscape");
const surface = $(".surface");
const cavern = $(".cavern");
const particle = $("#particle");
const trails = particle.getContext("2d");
const chamber = $("#chamber");
const detector = chamber.getContext("2d");
const replayDetector = $("#replay-detector");
const fieldSection = $("#field");
const fieldScreen = $(".field-screen");
const field = $("#field-canvas");
const readout = field.getContext("2d");
const controls = [...document.querySelectorAll("[data-stage]")];
const chapterLinks = [...document.querySelectorAll(".chapter-nav a")];
const mountain = $("#mountain");
const underground = $("#detector");

function circle(ctx, x, y, radius, fill, stroke, lineWidth = 1) {
  ctx.beginPath();
  ctx.arc(x, y, radius, 0, tau);
  if (fill) { ctx.fillStyle = fill; ctx.fill(); }
  if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = lineWidth; ctx.stroke(); }
}

function strokeLine(ctx, from, to, color, width = 1) {
  ctx.beginPath();
  ctx.moveTo(...from);
  ctx.lineTo(...to);
  ctx.strokeStyle = color;
  ctx.lineWidth = width;
  ctx.stroke();
}

function glow(ctx, x, y, radius, stops) {
  const fill = ctx.createRadialGradient(x, y, 0, x, y, radius);
  for (const [offset, color] of stops) fill.addColorStop(offset, color);
  circle(ctx, x, y, radius, fill);
}

let view = { width: 0, height: 0 };

function resizeParticle() {
  const { width, height } = landscape.getBoundingClientRect();
  const dpr = Math.min(devicePixelRatio || 1, 2);
  view = { width, height };
  particle.width = Math.round(width * dpr);
  particle.height = Math.round(height * dpr);
  trails.setTransform(dpr, 0, 0, dpr, 0, 0);
}

function pathPoint(t, w, h) {
  const start = [w * .065, h * .12];
  const handleA = [w * .22, h * .18];
  const handleB = [w * .43, h * .53];
  const end = [w * .60, h * .67];
  return start.map((v, i) => {
    const c = 1 - t;
    return c ** 3 * v + 3 * c ** 2 * t * handleA[i] + 3 * c * t ** 2 * handleB[i] + t ** 3 * end[i];
  });
}

function paintParticle(t, alpha, impact) {
  const { width: w, height: h } = view;
  trails.clearRect(0, 0, w, h);
  if (alpha <= 0 || !w) return;
  trails.globalAlpha = alpha;
  const [x, y] = pathPoint(t, w, h);
  const [a, b] = pathPoint(clamp(t - .28), w, h);
  const gradient = trails.createLinearGradient(a, b, x + .01, y);
  gradient.addColorStop(0, "#f3b24b00");
  gradient.addColorStop(.49, "#b57830b2");
  gradient.addColorStop(1, "#fff1ba");
  trails.beginPath();
  for (let i = 0; i <= 32; i++) {
    const [px, py] = pathPoint(mix(clamp(t - .28), t, i / 32), w, h);
    if (i === 0) trails.moveTo(px, py);
    else trails.lineTo(px, py);
  }
  trails.strokeStyle = gradient;
  trails.lineWidth = 2.4;
  trails.shadowBlur = 11;
  trails.shadowColor = "#bd832b";
  trails.stroke();
  trails.shadowBlur = 0;
  for (let i = 1; i <= 22; i++) {
    const offset = i / 90;
    if (offset > t) break;
    const [px, py] = pathPoint(t - offset, w, h);
    const scatter = i / 2.3;
    const sparkAlpha = clamp((1 - offset * 3.6) * alpha);
    circle(trails, px + Math.cos(i * 7.3) * scatter, py + Math.sin(i * 4.8) * scatter,
      1 + (i % 4) / 4, `rgba(242,186,88,${sparkAlpha})`);
  }
  glow(trails, x, y, 34 + impact * 38, [[0, "#ffffe9"], [.1, "#ffdf8c"], [.35, "#f6bb4660"], [1, "#f1a93800"]]);
  circle(trails, x, y, 3.2, "#fffdf1");
  if (impact > 0) circle(trails, x, y, 12 + 58 * impact, null, `rgba(249,218,137,${(1 - impact) * .66})`);
  trails.globalAlpha = 1;
}

function drawJourney() {
  if (reducedMotion.matches) return;
  const start = journey.getBoundingClientRect().top;
  const scroll = -start / Math.max(1, view.height);
  if (scroll < 0 || scroll > 3.4) return;
  const surfaceZoom = 1 + .21 * ease(.26, 1.3, scroll) + .51 * ease(1.28, 2.01, scroll);
  const reveal = ease(1.23, 1.94, scroll);
  const caveZoom = mix(.99, 1.24, ease(1.35, 2.42, scroll));
  surface.style.transform = `scale(${surfaceZoom})`;
  cavern.style.transform = `scale(${caveZoom})`;
  cavern.style.opacity = reveal;
  landscape.style.setProperty("--paper-light", (1 - reveal) * (.94 - .38 * ease(.42, 1.2, scroll)));
  const flight = ease(.16, 1.28, scroll);
  const visibility = ease(.16, .30, scroll) * (1 - ease(1.33, 1.92, scroll));
  paintParticle(flight, visibility, ease(1.14, 1.71, scroll));
}

const detectorRadiusMm = 600;
const fieldWallRadiusMm = 592.5;
const physical = pandaXTopCenters;
const virtual = bambooSRVirtualCenters;
const stages = [
  ["Sparse readout", "The 169 physical PMTs collect S2 light over their individual sensor areas."],
  ["Continuous light field", "The model estimates light intensity at any point using features for direct light and boundary reflections."],
  ["Virtual readout", "Integrating the light field over each virtual sensor area yields 1,261 predicted readings."],
];
const fieldName = $("#field-stage-name");
const fieldCaption = $("#field-stage-caption");
const fieldTexture = document.createElement("canvas");
fieldTexture.width = fieldTexture.height = 520;
const texture = fieldTexture.getContext("2d");
const fieldRadius = 224;
let lastStage = -1;
let lastValue = -1;

function lightAt(x, y) {
  const dx = x - .31;
  const dy = y + .19;
  const core = Math.exp(-((dx + .31 * dy) ** 2 * 14 + (dy - .18 * dx) ** 2 * 18));
  const spread = Math.exp(-((x - .08) ** 2 + (y + .06) ** 2) * 4.6);
  const halo = Math.exp(-((x - .26) ** 2 + (y + .12) ** 2) * 2.2);
  return clamp(core * .78 + spread * .16 + halo * .06);
}

const palette = [[11, 39, 33], [31, 102, 77], [92, 154, 111], [192, 194, 118], [253, 225, 148]];
function inkColor(level) {
  const n = Math.pow(clamp(level), .65) * (palette.length - 1);
  const low = Math.floor(n);
  const high = Math.min(palette.length - 1, low + 1);
  return palette[low].map((v, i) => Math.round(mix(v, palette[high][i], n - low)));
}

function prepareField() {
  const half = fieldTexture.width / 2;
  const pixels = texture.createImageData(half * 2, half * 2);
  for (let py = 0; py < half * 2; py++) {
    for (let px = 0; px < half * 2; px++) {
      const x = (px - half) / fieldRadius;
      const y = (py - half) / fieldRadius;
      const boundary = Math.hypot(x, y);
      if (boundary > 1) continue;
      const light = lightAt(x, y);
      const grain = Math.sin(px * 81.73 + py * 127.19) * .011;
      const contours = Math.abs(Math.sin(light * 39 + .6)) > .972 ? .038 : 0;
      const [r, g, b] = inkColor(light + grain + contours);
      const index = (py * half * 2 + px) * 4;
      pixels.data[index] = r;
      pixels.data[index + 1] = g;
      pixels.data[index + 2] = b;
      pixels.data[index + 3] = 255 * clamp((1 - boundary) * 160);
    }
  }
  texture.putImageData(pixels, 0, 0);
}

function drawPMTs(ctx, centers, photocathodeMm, alpha) {
  if (alpha <= 0) return;
  ctx.globalAlpha = alpha;
  const size = fieldRadius * photocathodeMm / fieldWallRadiusMm;
  for (const [xMm, yMm] of centers) {
    const x = xMm / fieldWallRadiusMm;
    const y = -yMm / fieldWallRadiusMm;
    const light = lightAt(x, y);
    const color = inkColor(light);
    circle(ctx, 260 + fieldRadius * x, 260 + fieldRadius * y, size,
      `rgb(${color.join(",")})`, "#c5d7ae70", photocathodeMm < 20 ? .48 : .8);
  }
  ctx.globalAlpha = 1;
}

function drawField(value) {
  if (Math.abs(value - lastValue) < .001 && value !== 0 && value !== 1 && value !== 2) return;
  if (lastValue === value) return;
  lastValue = value;
  const stage = Math.round(value);
  if (stage !== lastStage) {
    lastStage = stage;
    fieldName.textContent = stages[stage][0];
    fieldCaption.textContent = stages[stage][1];
    field.setAttribute("aria-label", stages[stage].join(". "));
    for (const button of controls) button.setAttribute("aria-pressed", String(Number(button.dataset.stage) === stage));
  }
  readout.clearRect(0, 0, 520, 520);
  circle(readout, 260, 260, 248, null, "#294e3d48", .9);
  circle(readout, 260, 260, 237, null, "#294e3d79", .85);
  circle(readout, 260, 260, fieldRadius, "#dde6d3", "#476c5650");
  for (let i = 0; i < 72; i++) {
    const angle = i * tau / 72;
    const inside = i % 6 === 0 ? 235 : 241;
    strokeLine(readout, [260 + inside * Math.cos(angle), 260 + inside * Math.sin(angle)],
      [260 + 245 * Math.cos(angle), 260 + 245 * Math.sin(angle)], "#3c6b52a0", .7);
  }
  const bloom = ease(0, .97, value) * (1 - ease(1.08, 2, value));
  readout.globalAlpha = bloom;
  readout.drawImage(fieldTexture, 0, 0);
  readout.globalAlpha = 1;
  drawPMTs(readout, physical, 32, 1 - ease(.10, .96, value));
  drawPMTs(readout, virtual, 12.5, ease(1.02, 2, value));
}

function ellipse(ctx, x, y, rx, ry, fill, stroke) {
  ctx.beginPath();
  ctx.ellipse(x, y, rx, ry, 0, 0, tau);
  if (fill) { ctx.fillStyle = fill; ctx.fill(); }
  if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = 1.35; ctx.stroke(); }
}

const pmtDisk = { x: 325, rx: 150, ry: 33, tubeRadiusMm: 36.7 };
const topPMTs = [...pandaXTopCenters].sort((a, b) => b[1] - a[1]);
const bottomPMTs = [...pandaXBottomCenters].sort((a, b) => b[1] - a[1]);
const eventX = 302;
const s1Y = 390;
const s2Y = 170;
const topY = 102;
const bottomY = 528;

function drawDetectorPMTs(ctx, centers, y, s2Intensity = 0) {
  const disk = pmtDisk;
  ellipse(ctx, disk.x, y, disk.rx, disk.ry, "#1a352a", "#a4c6a1c0");
  ctx.save();
  ctx.beginPath();
  ctx.ellipse(disk.x, y, disk.rx, disk.ry, 0, 0, tau);
  ctx.clip();
  for (const [xMm, yMm] of centers) {
    const x = xMm / detectorRadiusMm;
    const yOnPlane = -yMm / detectorRadiusMm;
    const distance = Math.hypot(disk.x + disk.rx * x - eventX, disk.rx * yOnPlane);
    const signal = Math.exp(-(distance ** 2) / (2 * 28 ** 2)) * s2Intensity;
    const radius = disk.tubeRadiusMm / detectorRadiusMm;
    const colors = [mix(84, 247, signal), mix(145, 218, signal), mix(132, 139, signal)];
    ellipse(ctx, disk.x + disk.rx * x, y + disk.ry * yOnPlane, disk.rx * radius, disk.ry * radius,
      `rgb(${colors.map(Math.round).join(",")})`, "#132f24b0");
  }
  ctx.restore();
}

function arrowHead(ctx, x, y, angle, color, size = 9) {
  const back = angle + Math.PI;
  ctx.beginPath();
  ctx.moveTo(x, y);
  ctx.lineTo(x + Math.cos(back + .43) * size, y + Math.sin(back + .43) * size);
  ctx.lineTo(x + Math.cos(back - .43) * size, y + Math.sin(back - .43) * size);
  ctx.closePath();
  ctx.fillStyle = color;
  ctx.fill();
}

function detectorLabel(ctx, lines, y, anchorX) {
  strokeLine(ctx, [anchorX, y], [501, y], "#afc4a0a0");
  ctx.fillStyle = "#d7e5d0";
  lines.forEach((line, i) => ctx.fillText(line, 513, y + 5 + i * 21));
}

function drawDetector(progress) {
  const c = detector;
  c.clearRect(0, 0, 650, 620);
  const left = pmtDisk.x - pmtDisk.rx;
  const right = pmtDisk.x + pmtDisk.rx;
  const glass = c.createLinearGradient(left, 0, right, 0);
  glass.addColorStop(0, "#40796233");
  glass.addColorStop(.52, "#42735a75");
  glass.addColorStop(1, "#477c5f29");
  c.fillStyle = glass;
  c.fillRect(left, topY, right - left, bottomY - topY);
  c.fillStyle = "#c9b86725";
  c.fillRect(left, 145, right - left, 47);
  for (let y = 248; y < 480; y += 30) ellipse(c, pmtDisk.x, y, pmtDisk.rx, 29, null, "#7bbca928");
  for (let x = left + 19; x < right; x += 27) strokeLine(c, [x, 222], [x, 480], "#7bbca92e");
  ellipse(c, pmtDisk.x, 145, pmtDisk.rx, 26, "#809a662e", "#a1c1a180");
  ellipse(c, pmtDisk.x, 192, pmtDisk.rx, 28, "#88b78d3c", "#a1c1a180");
  ellipse(c, pmtDisk.x, 225, pmtDisk.rx, 27, "#6e9c8650", "#a1c1a180");
  ellipse(c, pmtDisk.x, 482, pmtDisk.rx, 29, "#6e9c8650", "#a1c1a180");
  strokeLine(c, [left, topY], [left, bottomY], "#93c0ada6", 1.4);
  strokeLine(c, [right, topY], [right, bottomY], "#93c0ada6", 1.4);

  const flash = ease(.37, .44, progress);
  const drift = ease(.46, .80, progress);
  const s2 = ease(.80, .91, progress);
  drawDetectorPMTs(c, bottomPMTs, bottomY);
  drawDetectorPMTs(c, topPMTs, topY, s2);

  const entryX = 19;
  const entryY = 310;
  const incoming = ease(.08, .37, progress);
  const tipX = mix(entryX, eventX, incoming);
  const tipY = mix(entryY, s1Y, incoming);
  const particleColor = "#e9a287";
  c.setLineDash([7, 6]);
  strokeLine(c, [entryX, entryY], [tipX, tipY], particleColor, 2);
  c.setLineDash([]);
  if (incoming > 0) arrowHead(c, tipX, tipY, Math.atan2(s1Y - entryY, eventX - entryX), particleColor);
  if (incoming < 1) {
    glow(c, tipX, tipY, 18, [[0, "#fff1ca"], [.24, "#f3a87cc9"], [1, "#e9a28700"]]);
    circle(c, tipX, tipY, 3.4, "#fff1d7");
  }

  const driftTipY = mix(s1Y, s2Y, drift);
  const driftColor = "#a9ddc1";
  c.setLineDash([3, 6]);
  strokeLine(c, [eventX, s1Y], [eventX, driftTipY], driftColor, 1.8);
  c.setLineDash([]);
  if (drift > .05) arrowHead(c, eventX, driftTipY, -Math.PI / 2, driftColor, 10);
  for (let i = 1; i <= 5; i++) {
    if (drift > i * .052) circle(c, eventX, mix(s1Y, s2Y, drift - i * .052), 2.5, "#b5e2c5");
  }
  const light = [[0, "#fff5b8"], [.17, "#efcd80cb"], [1, "#f0b14200"]];
  if (flash > 0) {
    c.globalAlpha = flash;
    glow(c, eventX, s1Y, 47, light);
    circle(c, eventX, s1Y, 4.2, "#fff2b1");
    c.globalAlpha = 1;
  }
  if (s2) {
    c.globalAlpha = s2;
    glow(c, eventX, s2Y, 58, light);
    circle(c, eventX, s2Y, 5, "#fff2b1");
    c.globalAlpha = 1;
  }

  c.font = "18px system-ui, sans-serif";
  detectorLabel(c, ["Top array", "169 PMTs"], topY, right);
  detectorLabel(c, ["Anode"], 145, right);
  detectorLabel(c, ["Xenon gas"], 180, right);
  detectorLabel(c, ["Gate"], 225, right);
  detectorLabel(c, ["Liquid xenon"], 341, right);
  detectorLabel(c, ["Cathode"], 482, right);
  detectorLabel(c, ["Bottom array", "199 PMTs"], bottomY, right);
  c.fillStyle = particleColor;
  c.fillText("Unknown particle", entryX, 287);
  c.fillStyle = driftColor;
  c.fillText("Electron drift", eventX + 17, 301);
  c.font = "600 19px system-ui, sans-serif";
  c.fillStyle = "#f4d88c";
  if (flash > 0) c.fillText("S1", eventX + 16, s1Y + 7);
  if (s2 > 0) c.fillText("S2", eventX + 16, s2Y + 6);
}

let frame = 0;
let fieldOverride = null;
let chamberValue = -1;
const chamberDuration = 4800;
let chamberElapsed = 0;
let chamberLastTime = null;
let chamberStarted = false;
let chamberReplay = false;

function updateChamber(time) {
  const bounds = chamber.getBoundingClientRect();
  const visibleHeight = Math.max(0, Math.min(bounds.bottom, innerHeight) - Math.max(bounds.top, 0));
  const availableHeight = Math.min(bounds.height, innerHeight);
  const visibleRatio = availableHeight > 0 ? visibleHeight / availableHeight : 0;
  const holdStill = reducedMotion.matches && !chamberReplay;
  if (!holdStill && !chamberStarted && visibleRatio >= .78) chamberStarted = true;
  if (!holdStill && chamberStarted && visibleRatio >= .62 && chamberElapsed < chamberDuration) {
    if (chamberLastTime !== null) chamberElapsed += Math.min(time - chamberLastTime, 50);
    chamberLastTime = time;
    if (chamberElapsed < chamberDuration) requestUpdate();
  } else {
    chamberLastTime = null;
  }

  const diagramProgress = holdStill ? 1 : clamp(chamberElapsed / chamberDuration);
  if (Math.abs(chamberValue - diagramProgress) > .005) {
    chamberValue = diagramProgress;
    drawDetector(chamberValue);
  }
}

function update(time) {
  frame = 0;
  drawJourney();
  updateChamber(time);
  const screenHeight = innerHeight;
  const fieldTop = fieldSection.getBoundingClientRect().top;
  const scrollRoom = fieldSection.offsetHeight - fieldScreen.offsetHeight;
  if (fieldOverride && Math.abs(scrollY - fieldOverride.scroll) > Math.max(42, screenHeight * .09)) fieldOverride = null;
  const automatic = !reducedMotion.matches && scrollRoom > 0 ? clamp(-fieldTop / scrollRoom) * 2 : 0;
  let fieldValue = automatic;
  if (fieldOverride) {
    const amount = reducedMotion.matches ? 1 : ease(0, 440, performance.now() - fieldOverride.start);
    fieldValue = mix(fieldOverride.from, fieldOverride.value, amount);
    if (amount < 1) requestUpdate();
  }
  if (fieldTop < screenHeight * 2) {
    if (!fieldReady) {
      prepareField();
      fieldReady = true;
    }
    drawField(fieldValue);
  }
  const current = fieldTop < screenHeight * .5 ? 3 : underground.getBoundingClientRect().top < screenHeight * .5 ? 2
    : mountain.getBoundingClientRect().top < screenHeight * .5 ? 1 : 0;
  for (const [index, item] of chapterLinks.entries()) {
    if (index === current) item.setAttribute("aria-current", "location");
    else item.removeAttribute("aria-current");
  }
}

function requestUpdate() {
  if (!frame) frame = requestAnimationFrame(update);
}

for (const button of controls) {
  button.addEventListener("click", () => {
    fieldOverride = { from: lastValue, value: Number(button.dataset.stage), scroll: scrollY, start: performance.now() };
    requestUpdate();
  });
}

replayDetector.addEventListener("click", () => {
  chamberElapsed = 0;
  chamberLastTime = null;
  chamberStarted = true;
  chamberReplay = true;
  requestUpdate();
});

let fieldReady = false;
function loadCave() {
  journey.style.setProperty("--cave-image", 'url("assets/cavern.webp")');
  removeEventListener("scroll", loadCave);
  removeEventListener("load", loadCave);
}
addEventListener("scroll", loadCave, {passive:true});
addEventListener("load", loadCave);
resizeParticle();
requestUpdate();
addEventListener("scroll", requestUpdate, { passive: true });
addEventListener("resize", () => { resizeParticle(); requestUpdate(); });
reducedMotion.addEventListener("change", () => {
  surface.style.transform = "";
  cavern.style.transform = "";
  cavern.style.opacity = "";
  requestUpdate();
});

(() => {
  const dialog = document.querySelector("#diagram");
  for (const id of ["zoom", "enlarge"]) {
    document.getElementById(id).onclick = () => dialog.showModal();
  }
  dialog.onclick = event => { if (event.target === dialog) dialog.close(); };
  const data = [
    ["LR COG",11.01,8.16,6.88], ["WIRE",7.04,5.85,4.95],
    ["FFN",6.96,4.83,4.18], ["BambooSR",6.65,4.19,3.57]
  ];
  const metrics = ["Fitted inward width","Central 68% half-width","Mean absolute wall residual"];
  const tabs = document.querySelectorAll(".switch button");
  const chart = document.querySelector("#bars");
  const rows = data.map(([label]) => {
    const row = document.createElement("div");
    row.className = "rowbar";
    row.innerHTML = "<span>"+label+"</span><i></i><span></span>";
    chart.append(row);
    return row;
  });
  tabs.forEach((tab, i) => tab.onclick = () => {
    tabs.forEach(t => t.setAttribute("aria-pressed",String(t===tab)));
    rows.forEach((row, j) => {
      const value = data[j][i+1];
      row.children[1].style.width = (value / 12 * 100)+"%";
      row.lastChild.textContent = value.toFixed(2);
    });
    document.querySelector("#measure").textContent = metrics[i]+" (mm) · Lower is better";
  });
  tabs[0].click();
  const copy = document.querySelector("#copybib");
  copy.onclick = async () => {
    const bib = document.querySelector("#bib");
    try {
      await navigator.clipboard.writeText(bib.textContent);
      copy.textContent = "Copied";
    } catch {
      const range = document.createRange();
      range.selectNodeContents(bib);
      const selection = getSelection();
      selection.removeAllRanges();
      selection.addRange(range);
      copy.textContent = document.execCommand("copy") ? "Copied" : "Press Ctrl/Cmd + C";
    }
    setTimeout(()=>copy.textContent="Copy BibTeX",2500);
  };
})();
(() => {
  const get = id => document.getElementById(id);
  const topbar = document.querySelector('header.top');
  let prev = scrollY, nearTop = false;
  function syncNav(){
    const past = scrollY > 70;
    topbar.classList.toggle('past',past);
    if (!past || nearTop || scrollY < prev - 1) topbar.classList.remove('away');
    else if (scrollY > prev) topbar.classList.add('away');
    prev = scrollY;
  }
  addEventListener('scroll',syncNav,{passive:true});
  addEventListener('pointermove',e=>{
    if(e.pointerType !== 'mouse') return;
    if(e.clientY < 42){nearTop=true;topbar.classList.remove('away')}
    else if(e.clientY>topbar.offsetHeight+26 && nearTop){
      nearTop=false;
      if(scrollY>70)topbar.classList.add('away');
    }
  });
  topbar.addEventListener('click',e=>{
    if(e.target.closest('a')){nearTop=false;e.target.closest('a').blur()}
  });
  syncNav();
  function toggle(id,render){
    const items = get(id).querySelectorAll('button');
    items.forEach((b,i)=>b.onclick=()=>{
      items.forEach(t=>t.setAttribute('aria-pressed',String(t===b)));
      render(i);
    });
    items[0].click();
  }
  toggle('regions', i=>{
    const [u,v]=pandaXTopCenters[2];
    const circle=(x,y,r,c)=>'<circle cx="'+x+'" cy="'+(-y)+'" r="'+r+'" fill="'+c+'"/>';
    let svg=circle(0,0,594,'#688571')+circle(0,0,591,i===0?'#b78a40':'#10281f');
    if(i===0) svg+=circle(0,0,520,'#10281f');
    for(const [x,y] of bambooSRVirtualCenters){
      const hot=i===1 && Math.hypot(x-u,y-v)<=32;
      svg+=circle(x,y,10,hot?'#ffdf8d':i===0 && Math.hypot(x,y)>520?'#edd89f':i===2?'#94c9a8':'#507a64');
    }
    if(i===1) svg+='<g fill="none" stroke="#ffdb80" stroke-width="4"><circle cx="'+u+'" cy="'+(-v)+'" r="32"/><path d="M98 19 L230 -140 H490"/></g><text x="240" y="-160" font-size="56" fill="#ffdf8d">PMT3</text>';
    const key=['Source radius ≥ 520 mm','32 mm around the inactive PMT','All 1,261 virtual channels'][i];
    get('maskmap').innerHTML=svg;
    get('maskmap').setAttribute('aria-label',key);
    get('mapkey').textContent=key;
    get('region-info').textContent=[
      'Select events by their true source radius, then score all output channels. The gold band marks where the events originate.',
      'Across all test events, score only virtual channels centered within 32 mm of the inactive sensor. The model never sees a signal from PMT3.',
      'Score all channels for all 11,280 events. Averaging across the detector makes the gains in the two challenging regions less apparent.'
    ][i];
  });
})();
(() => {
  const [tracks, pet, plasma, more] = document.querySelectorAll('.atlas svg');
  const gold = '#f3cf80';
  const seq = (n, draw) => Array.from({length:n}, (_,i)=>draw(i)).join('');
  const dot = (x,y,r,extra='') => '<circle cx="'+x+'" cy="'+y+'" r="'+r+'" fill="'+gold+'" stroke="none" '+extra+'/>';
  const turn = (angle,body) => '<g transform="rotate('+angle+')">'+body+'</g>';
  const ring = (r,extra='')=>'<circle r="'+r+'" '+extra+'/>';
  const frame = ring(102,'opacity=".32"') + seq(60,i=>turn(i*6,'<path opacity=".45" d="M0 -102 V-'+(i%5?105:109)+'"/>'));
  const glow = (x,y) => seq(10,i=>dot(x,y,3+i*2,'opacity=".045"'))+dot(x,y,2.8);
  tracks.innerHTML = frame + [31,55,78,91].map(r=>ring(r,'opacity=".4" stroke-dasharray="2 3"')).join('') +
    seq(13,i=>{
      const k=i%2?1:-1, r=48+(i*17)%51;
      return turn(i*137.5,'<path stroke="'+(i%3?'#9dceb2':gold)+'" d="M0 0 Q'+(k*38)+' '+(-r*.38)+' 0 '+(-r)+'"/>'+dot(0,-r,1.9));
    }) + '<path d="M0 0 C38 4 46 55 12 60 S-14 15 6 26 S5 49 0 38" stroke="#ebcc83"/>'+glow(0,0);
  pet.innerHTML = frame + seq(36,i=>turn(i*10,'<rect x="-6.2" y="-96" width="12.4" height="16" rx="1" fill="'+(i%9===0?gold:'#497c68')+'" stroke-width=".65"/>'))+
    seq(6,i=>'<ellipse rx="'+(39-i*5)+'" ry="'+(58-i*7)+'" opacity=".55" transform="rotate(14)"/>')+
    seq(7,i=>turn(i*26+9,'<path d="M-80 0 H80" stroke="#edc983" opacity=".68"/>'+dot(-80,0,2)+dot(80,0,2)))+glow(0,0);
  plasma.innerHTML=frame+turn(-23,seq(42,i=>{
    const t=i*Math.PI/21;
    return '<ellipse cx="'+(69*Math.cos(t))+'" cy="'+(35*Math.sin(t))+'" rx="24" ry="32" transform="rotate('+(30*Math.cos(t))+' '+(69*Math.cos(t))+' '+(35*Math.sin(t))+')" opacity=".62"/>';
  })+seq(7,i=>'<ellipse rx="'+(66+i)+'" ry="'+(32+i)+'" stroke="'+gold+'" opacity=".64"/>')+glow(0,35));
  more.innerHTML = ring(102,'class="orbit" stroke-dasharray="2 6" opacity=".65"')+
    seq(3,i=>glow(i*32-32,0))+seq(3,i=>dot(i*32-32,0,5,'class="bead"'));
})();
(() => {
 const view = document.querySelector('#keepsake');
 const img = view.querySelector('img');
 let request = 0;
 const preload = new IntersectionObserver(entries => {
   if (!entries.some(entry => entry.isIntersecting)) return;
   document.querySelectorAll('.pair img').forEach(card => card.loading = 'eager');
   preload.disconnect();
 }, {rootMargin: '2500px 0px'});
 preload.observe(document.querySelector('#resources'));
 for (const button of document.querySelectorAll('.pair button')) {
   button.onclick = async () => {
     const token = ++request;
     const card = button.querySelector('img');
     img.src = card.src;
     img.alt = card.alt;
     img.style.background = card.style.background;
     img.style.width = 'min(92vw,60.71vh)';
     img.style.aspectRatio = '5/7';
     view.showModal();
     const full = new Image();
     full.src = card.dataset.full;
     try {
       await full.decode();
       if (view.open && token === request) img.src = full.src;
     } catch { /* Keep the preview if the original is unavailable. */ }
   };
 }
 view.onclick = () => view.close();
})();

const affiliations = document.querySelector(".credits details");
const mobileHero = window.matchMedia("(max-width: 730px)");
function updateAffiliations() {
  affiliations.open = !mobileHero.matches;
}
updateAffiliations();
mobileHero.addEventListener("change", updateAffiliations);
