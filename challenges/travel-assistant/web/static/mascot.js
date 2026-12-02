(() => {
  const pet = document.getElementById('mascotPet');
  if (!pet) return;
  const img = pet.querySelector('img');
  const bubble = pet.querySelector('.mascot-bubble');
  const bubbleCopy = bubble.querySelector('.mascot-bubble-copy');
  const states = {
    awake: '/static/mascot/hover.png?v=3',
    alert: '/static/mascot/alert.png?v=2',
    drag: '/static/mascot/drag.png?v=2',
  };
  const sleepFrames = Array.from({length: 6}, (_, i) => `/static/mascot/sleep-${i + 1}.png?v=2`);
  let activePointer = null;
  let offsetX = 0;
  let offsetY = 0;
  let sleepFrame = 0;
  let sleepAnimation;
  let overrunText = '';

  function stopSleepAnimation() { clearInterval(sleepAnimation); sleepAnimation = null; }
  function startSleepAnimation() {
    stopSleepAnimation();
    pet.dataset.state = 'sleep';
    img.alt = '睡着的小猪';
    sleepFrame = 0;
    img.src = sleepFrames[sleepFrame];
    sleepAnimation = setInterval(() => {
      if (activePointer !== null || pet.matches(':hover')) return;
      sleepFrame = (sleepFrame + 1) % sleepFrames.length;
      img.src = sleepFrames[sleepFrame];
    }, 900);
  }
  function setState(name) {
    stopSleepAnimation();
    pet.dataset.state = name;
    img.src = states[name];
    img.alt = { awake: '醒着的小猪', alert: '正在提醒的小猪', drag: '被拖动的小猪' }[name];
  }
  function updateRestingState() {
    if (activePointer !== null) return;
    if (overrunText) setState('alert');
    else if (pet.matches(':hover')) setState('awake');
    else startSleepAnimation();
  }
  function positionBubble() {
    if (!overrunText) return;
    const r = pet.getBoundingClientRect();
    const width = bubble.offsetWidth;
    const height = bubble.offsetHeight;
    const margin = 8;
    const sideGap = 2;
    let left = r.left - width - sideGap;
    let side = 'left';
    if (left < margin) {
      left = r.right + sideGap;
      side = 'right';
      if (left + width > innerWidth - margin) {
        left = r.left + (r.width - width) / 2;
        side = 'center';
      }
    }
    const centered = side === 'center';
    const above = centered ? r.top - height - 20 : r.top + 36 - height;
    const below = centered ? r.bottom + 20 : r.top + 48;
    const showBelow = above < margin && innerHeight - below > above + height;
    const top = Math.max(margin, Math.min(innerHeight - height - margin, showBelow ? below : above));
    left = Math.max(margin, Math.min(innerWidth - width - margin, left));
    bubble.style.left = `${left - r.left}px`;
    bubble.style.top = `${top - r.top}px`;
    bubble.dataset.side = side;
    bubble.classList.toggle('below', showBelow);
  }
  function place(x, y) {
    const r = pet.getBoundingClientRect();
    const left = Math.max(0, Math.min(innerWidth - r.width, x));
    const top = Math.max(0, Math.min(innerHeight - r.height, y));
    pet.style.left = `${left}px`;
    pet.style.top = `${top}px`;
    pet.style.right = 'auto';
    pet.style.bottom = 'auto';
    positionBubble();
  }
  pet.addEventListener('pointerenter', updateRestingState);
  pet.addEventListener('pointerleave', updateRestingState);
  pet.addEventListener('pointerdown', event => {
    if (event.button !== 0) return;
    const r = pet.getBoundingClientRect();
    activePointer = event.pointerId;
    offsetX = event.clientX - r.left;
    offsetY = event.clientY - r.top;
    pet.classList.add('dragging');
    pet.setPointerCapture(event.pointerId);
    setState('drag');
    event.preventDefault();
  });
  pet.addEventListener('pointermove', event => {
    if (event.pointerId !== activePointer) return;
    place(event.clientX - offsetX, event.clientY - offsetY);
  });
  function release(event) {
    if (event.pointerId !== activePointer) return;
    activePointer = null;
    pet.classList.remove('dragging');
    updateRestingState();
  }
  pet.addEventListener('pointerup', release);
  pet.addEventListener('pointercancel', release);
  addEventListener('resize', () => {
    if (pet.style.left) place(parseFloat(pet.style.left), parseFloat(pet.style.top));
    else positionBubble();
  });

  window.TravelMascot = {
    setTimeWindowOverruns(overruns) {
      const lines = overruns.map(({ day, minutes }) => [`第 ${day} 天超出时间窗`, `${minutes} 分钟`]);
      const text = lines.map(line => line.join(' ')).join('\n');
      if (text === overrunText) return;
      overrunText = text;
      bubbleCopy.replaceChildren(...lines.map(([label, minutes]) => {
        const row = document.createElement('span');
        const duration = document.createElement('span');
        duration.className = 'mascot-bubble-minutes';
        duration.textContent = minutes;
        row.append(label, ' ', duration);
        return row;
      }));
      positionBubble();
      bubble.classList.toggle('visible', Boolean(text));
      updateRestingState();
    },
  };
  startSleepAnimation();
})();
