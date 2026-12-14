import { mountCharacter } from "./character.js";

const $ = id => document.getElementById(id);
const read = (key, fallback) => { try { return localStorage.getItem(key) ?? fallback; } catch { return fallback; } };
let gazeEnabled = read("yunque.companion.gaze", "1") !== "0";
let pointerFrame;
const character = mountCharacter($("mainCharacter"));

let cachedCharRect = null;
function updateCachedCharRect() {
  const el = $("mainCharacter");
  if (el) cachedCharRect = el.getBoundingClientRect();
}

$("mainCharacter")?.addEventListener("character-ready", () => {
  updateCachedCharRect();
  character.setEnabled(gazeEnabled);
});

document.querySelectorAll("[data-open-view]").forEach(button => {
  button.onclick = () => window.setView?.(button.dataset.openView);
});
if ($("homeBackButton")) $("homeBackButton").onclick = () => window.setView?.("home");
if ($("brandHomeButton")) $("brandHomeButton").onclick = () => window.setView?.("home");

window.addEventListener("resize", updateCachedCharRect, { passive: true });
$("companionStage")?.addEventListener("transitionend", updateCachedCharRect, { passive: true });
window.addEventListener("yunque:view", () => {
  character.pauseForTransition?.(420);
  setTimeout(updateCachedCharRect, 450);
});

document.addEventListener("pointermove", event => {
  if (!character.supportsGaze || !gazeEnabled) return;
  if (pointerFrame) return;
  const cx = event.clientX;
  const cy = event.clientY;
  pointerFrame = requestAnimationFrame(() => {
    pointerFrame = 0;
    if (!cachedCharRect || !cachedCharRect.width) updateCachedCharRect();
    const rect = cachedCharRect;
    if (!rect || !rect.width) return;
    character.lookAt((cx - rect.left - rect.width / 2) / 280, (cy - rect.top - rect.height * 0.27) / 280);
  });
}, { passive: true });
document.documentElement.addEventListener("pointerleave", () => character.lookAt(0, 0));
window.addEventListener("blur", () => character.lookAt(0, 0));

// Interactive floating tilt + cursor spotlight for home glass cards
if (!window.matchMedia("(prefers-reduced-motion: reduce)").matches && window.matchMedia("(hover: hover)").matches) {
  document.querySelectorAll(".home-quick-card, .lark-greeting-bubble").forEach(card => {
    const maxTilt = card.classList.contains("lark-greeting-bubble") ? 2.5 : 4.2;
    const liftY = card.classList.contains("lark-greeting-bubble") ? -5 : -6;
    card.addEventListener("pointermove", event => {
      const rect = card.getBoundingClientRect();
      if (!rect.width || !rect.height) return;
      const px = (event.clientX - rect.left) / rect.width;
      const py = (event.clientY - rect.top) / rect.height;
      card.style.setProperty("--mx", `${(px * 100).toFixed(1)}%`);
      card.style.setProperty("--my", `${(py * 100).toFixed(1)}%`);
      const rx = ((0.5 - py) * maxTilt * 2).toFixed(2);
      const ry = ((px - 0.5) * maxTilt * 2).toFixed(2);
      card.style.transform = `perspective(820px) rotateX(${rx}deg) rotateY(${ry}deg) translateY(${liftY}px) scale(1.015)`;
    }, { passive: true });
    card.addEventListener("pointerleave", () => {
      card.style.transform = "";
    });
  });
}

// Left floating sidebar proximity auto-expand & auto-collapse
const floatingSidebar = document.querySelector(".companion-app .topbar");
if (floatingSidebar) {
  let sidebarExpanded = false;
  document.addEventListener("pointermove", event => {
    const x = event.clientX;
    if (!sidebarExpanded && x <= 74) {
      sidebarExpanded = true;
      floatingSidebar.classList.add("is-expanded");
    } else if (sidebarExpanded && x > 210 && !floatingSidebar.matches(":hover")) {
      sidebarExpanded = false;
      floatingSidebar.classList.remove("is-expanded");
    }
  }, { passive: true });
  document.documentElement.addEventListener("pointerleave", () => {
    sidebarExpanded = false;
    floatingSidebar.classList.remove("is-expanded");
  });
}
