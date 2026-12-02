(() => {
  'use strict';

  const selector = 'button, summary, .plan-item, .conv-item, .lib-card, .plan-name, .fedge-label, .leaflet-bar a, .leaflet-popup-close-button';
  const pointers = new Map();
  const keyboards = new WeakMap();
  const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)');

  function target(event) {
    const element = event.target instanceof Element ? event.target : null;
    if (!element || element.closest('input, textarea, select, option')) return null;
    const control = element.closest(selector);
    if (!control || control.matches(':disabled') || control.getAttribute('aria-disabled') === 'true') return null;
    return control;
  }

  function rebound(control) {
    control.classList.remove('is-pressing');
    if (reducedMotion.matches || !control.isConnected) return;
    control.classList.remove('is-rebounding');
    void control.offsetWidth;
    control.classList.add('is-rebounding');
  }

  document.addEventListener('pointerdown', event => {
    if (event.button !== 0) return;
    const control = target(event);
    if (!control) return;
    control.classList.remove('is-rebounding');
    control.classList.add('is-pressing');
    pointers.set(event.pointerId, control);
  }, true);

  document.addEventListener('pointerup', event => {
    const control = pointers.get(event.pointerId);
    if (!control) return;
    pointers.delete(event.pointerId);
    rebound(control);
  }, true);

  document.addEventListener('pointercancel', event => {
    const control = pointers.get(event.pointerId);
    if (!control) return;
    pointers.delete(event.pointerId);
    control.classList.remove('is-pressing');
  }, true);

  document.addEventListener('keydown', event => {
    if (event.key !== ' ' && event.key !== 'Enter') return;
    const control = target(event);
    if (!control || event.repeat) return;
    control.classList.remove('is-rebounding');
    control.classList.add('is-pressing');
    keyboards.set(control, event.key);
  }, true);

  document.addEventListener('keyup', event => {
    const control = target(event);
    if (!control || keyboards.get(control) !== event.key) return;
    keyboards.delete(control);
    rebound(control);
  }, true);

  document.addEventListener('animationend', event => {
    if (event.target instanceof Element) event.target.classList.remove('is-rebounding');
  }, true);

  window.addEventListener('blur', () => {
    for (const control of pointers.values()) control.classList.remove('is-pressing');
    pointers.clear();
  });
})();
