// The page only plays stored videos and shows stored numbers (DATA, from data.js).
const $ = (id) => document.getElementById(id);
const video = $("video"), frame = $("frame"), play = $("play");
const REAL_FRAMES = 4;            // the dream starts after these
const RULER_CM = 35;              // right end of the distance ruler
let policy = DATA.policies[0], start = 0;

function policyName(id) {
  if (id === "random") return "Random flailing";
  const noise = id.match(/_n([\d.]+)$/);
  return noise ? `Best policy, shaky hands (${noise[1]})` : `Trained for ${id.match(/_(\d+)k/)[1]},000 steps`;
}

// --- player ---------------------------------------------------------------
function showFrame(f) {
  frame.value = f;
  $("phase").textContent = f < REAL_FRAMES ? `Frame ${f}: both real` : `Frame ${f}: imagined`;
}

function load(autoplay = true) {
  video.src = `videos/${policy.id}_${start + 1}.mp4`;
  if (autoplay) playVideo();
  showFrame(0);
  $("phase").textContent = "Loading…";
  drawRuler();
  document.querySelectorAll("#slope .row").forEach((r) => r.classList.toggle("on", r.dataset.id === policy.id));
  const on = document.querySelector("#slope .row.on");
  on.parentNode.append(on);       // draw the chosen line on top
}

let wanted = false;               // should the video be running?
function playVideo() { wanted = true; video.play().catch(() => {}); }     // if the browser refuses, the button still says Play
function pauseVideo() { wanted = false; video.pause(); }

play.onclick = video.onclick = () => { video.paused ? playVideo() : pauseVideo(); };
// Browsers stop silent videos in hidden tabs; carry on when the visitor comes back
document.addEventListener("visibilitychange", () => { if (!document.hidden && wanted) playVideo(); });
video.onloadeddata = () => showFrame(0);
video.onplay = () => { play.textContent = "Pause"; };
video.onpause = () => { play.textContent = "Play"; };
let dragging = false, resume = false;
frame.oninput = () => {            // hold the picture while dragging ...
  if (!dragging) { dragging = true; resume = !video.paused; }
  pauseVideo();
  video.currentTime = (+frame.value + 0.5) / DATA.fps;
  showFrame(+frame.value);
};
frame.onchange = () => {           // ... and carry on after letting go, if it was playing
  dragging = false;
  if (resume) playVideo();
};
(function follow() {
  if (!video.paused && video.readyState > 1) showFrame(Math.min(100, Math.floor(video.currentTime * DATA.fps)));
  requestAnimationFrame(follow);
})();

// --- distance ruler -------------------------------------------------------
function drawRuler() {
  const from = policy.start[start], real = policy.real[start], dream = policy.dream[start];
  const mark = (cls, cm, text, colour) =>
    `<div class="mark ${cls}" style="left:${(cm / RULER_CM) * 100}%;--c:${colour}"><span>${text}</span></div>`;
  $("ruler").innerHTML = '<div class="line"></div>' + mark("goal down", 0, "Goal", "var(--goal)") +
    mark("start down", from, `Start ${from.toFixed(1)} cm`, "") +
    mark("real up", real, "Real", "var(--text)") + mark("dream up", dream, "Dream", "var(--dream)");
  separate($("ruler").querySelector(".real span"), $("ruler").querySelector(".dream span"));
  const said = `The can ended ${real.toFixed(1)} cm from the goal in reality and ${dream.toFixed(1)} cm in the dream.`;
  $("ruler").setAttribute("aria-label", `Distance from the goal. The can started at ${from.toFixed(1)} cm. ${said}`);
  $("outcome").textContent = said;
}

function separate(a, b) {          // push two labels apart when their marks are close
  const [l, r] = a.getBoundingClientRect().left <= b.getBoundingClientRect().left ? [a, b] : [b, a];
  const overlap = l.getBoundingClientRect().right + 8 - r.getBoundingClientRect().left;
  if (overlap > 0) { l.style.marginLeft = `${-overlap / 2}px`; r.style.marginLeft = `${overlap / 2}px`; }
}
addEventListener("resize", drawRuler);

// --- choices --------------------------------------------------------------
function choices(box, name, items, onPick) {
  box.innerHTML = items.map((html, i) =>
    `<label><input type="radio" name="${name}" value="${i}" ${i ? "" : "checked"}>${html}</label>`).join("");
  box.onchange = (e) => { onPick(+e.target.value); load(); };
}
choices($("policies"), "policy", DATA.policies.map((p) => `<b>${p.realRank}</b><span>${policyName(p.id)}</span>`),
  (i) => { policy = DATA.policies[i]; });
choices($("starts"), "start", policy.start.map((_, i) => i + 1), (i) => { start = i; });

// --- ranking: real rank on the left, dream rank on the right ----------------
$("rho").textContent = DATA.spearman.toFixed(2);
$("range").textContent = `95% range over start positions: ${DATA.low.toFixed(2)} to ${DATA.high.toFixed(2)}.`;
const y = (rank) => 58 + (rank - 1) * 46, X0 = 285, X1 = 505;
$("slope").innerHTML = `<text class="head" x="${X0}" y="22" text-anchor="end">Real rank</text>
  <text class="head" x="${X1 + 40}" y="22" text-anchor="end">Dream rank</text><g>` + DATA.policies.map((p, i) => {
  const line = `M${X0} ${y(p.realRank)}L${X1} ${y(p.dreamRank)}`;
  return `<g class="row" data-id="${p.id}" data-i="${i}" tabindex="0" role="button"
    aria-label="${policyName(p.id)}: rank ${p.realRank} in reality, ${p.dreamRank} in the dream. Watch it.">
    <path class="hit" d="${line}"/><path d="${line}"/>
    <circle cx="${X0}" cy="${y(p.realRank)}" r="6"/><circle cx="${X1}" cy="${y(p.dreamRank)}" r="6"/>
    <text x="${X0 - 16}" y="${y(p.realRank) + 5}" text-anchor="end">${policyName(p.id)}  ${p.realRank}</text>
    <text x="${X1 + 16}" y="${y(p.dreamRank) + 5}">${p.dreamRank}</text></g>`;
}).join("") + "</g>";

const tip = $("tip");
function showTip(row) {
  const p = DATA.policies[row.dataset.i], box = $("slope").getBoundingClientRect(), k = box.width / 560;
  tip.textContent = `${policyName(p.id)}: ${p.realMean.toFixed(1)} cm from the goal in reality, ${p.dreamMean.toFixed(1)} cm in the dream`;
  tip.hidden = false;
  const top = ((y(p.realRank) + y(p.dreamRank)) / 2) * k;
  tip.style.left = `${Math.max(0, ((X0 + X1) / 2) * k - tip.offsetWidth / 2)}px`;
  tip.style.top = `${top > tip.offsetHeight + 20 ? top - tip.offsetHeight - 14 : top + 18}px`;
}
document.querySelectorAll("#slope .row").forEach((row) => {
  const pick = () => { document.querySelectorAll("[name=policy]")[row.dataset.i].click(); };
  row.onclick = pick;
  row.onkeydown = (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); pick(); row.focus(); } };
  row.onmouseenter = row.onfocus = () => showTip(row);
  row.onmouseleave = row.onblur = () => { tip.hidden = true; };
});
$("table").innerHTML = DATA.policies.map((p) => `<tr><td>${policyName(p.id)}</td><td>${p.realRank}</td><td>${p.dreamRank}</td>
  <td>${p.realMean.toFixed(1)} cm</td><td>${p.dreamMean.toFixed(1)} cm</td></tr>`).join("");

load(!matchMedia("(prefers-reduced-motion: reduce)").matches);   // don't start by itself for people who turned motion off
