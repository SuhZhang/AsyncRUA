'use strict';

const $ = selector => document.querySelector(selector);
const $$ = selector => [...document.querySelectorAll(selector)];
const clamp = (number, min, max) => Math.min(max, Math.max(min, number));

function setupNavigation() {
  const header = $('.masthead');
  const toggle = $('.nav-toggle');
  const links = $('#section-links');
  const sections = $$('#section-links a[href^="#"]').map(link => ({
    link, target: document.getElementById(link.hash.slice(1))
  }));
  const narrow = matchMedia('(max-width: 800px)');
  const expanded = () => toggle.getAttribute('aria-expanded') === 'true';
  function menu(open) {
    toggle.setAttribute('aria-expanded', String(open));
    toggle.querySelector('span').textContent = open ? 'Close' : 'Menu';
    toggle.querySelector('use').setAttribute('href', open ? '#close' : '#down');
  }
  toggle.addEventListener('click', () => menu(!expanded()));
  links.addEventListener('click', event => {
    if (expanded() && event.target.closest('a')) menu(false);
  });
  function dismiss(event) {
    if (expanded() && !toggle.contains(event.target) && !links.contains(event.target)) menu(false);
  }
  document.addEventListener('pointerdown', dismiss);
  document.addEventListener('focusin', dismiss);
  document.addEventListener('keydown', event => {
    if (event.key === 'Escape' && expanded()) {
      menu(false);
      toggle.focus({preventScroll:true});
    }
  });
  narrow.addEventListener('change', () => {
    if (narrow.matches && links.contains(document.activeElement)) toggle.focus({preventScroll:true});
    else if (!narrow.matches && document.activeElement === toggle) sections[0].link.focus({preventScroll:true});
    menu(false);
  });

  // Observe the reading position without rewriting the selected task or URL fragment.
  let selected, scheduled = false;
  function update() {
    scheduled = false;
    const boundary = header.getBoundingClientRect().bottom + 20;
    const atEnd = scrollY > 0 && scrollY + innerHeight >= document.documentElement.scrollHeight - 2;
    let current;
    for (const {link,target} of sections) {
      if (atEnd || target.getBoundingClientRect().top <= boundary) current = link;
    }
    if (current === selected) return;
    selected?.removeAttribute('aria-current');
    current?.setAttribute('aria-current','location');
    selected = current;
  }
  function schedule() {
    if (!scheduled) requestAnimationFrame(update);
    scheduled = true;
  }
  window.addEventListener('scroll', schedule, {passive:true});
  window.addEventListener('pageshow', schedule);
  window.addEventListener('resize', schedule);
  const layout = new ResizeObserver(schedule);
  layout.observe(header);
  layout.observe(document.body);
  update();
}

setupNavigation();

function setupPlayer() {
  const video = $('#film');
  const screen = $('#screens');
  const panels = $$('.screen');
  const tracks = $$('.track');
  const mask = $('.screen.sync .inference-mask');
  const lanes = [];
  const context = $('#comparison').getContext('2d', { alpha: false });
  const tasks = $$('.gallery button');
  const play = $('#playback');
  const seek = $('#seek');
  const rate = $('#rate');
  const modal = $('#large');
  const player = $('#player');
  const cursor = $('#cursor');
  const reduced = matchMedia('(prefers-reduced-motion: reduce)');
  let index = 0, duration, pair;
  let wanted = !reduced.matches;
  let visible = true;
  let restartTimer = 0;
  let scrubbing = false;

  const time = ms => (ms/1000).toFixed(2) + ' s';
  const percent = ms => 100 * ms / duration + '%';
  const active = () => wanted && visible && !document.hidden && !scrubbing;
  const status = () => {
    const playing = !video.paused || !!restartTimer;
    const action = playing ? 'Pause' : 'Play';
    play.title = action;
    play.setAttribute('aria-label', action);
    play.querySelector('use').setAttribute('href', playing ? '#pause' : '#play');
  };

  function clock(ms) {
    ms = clamp(ms, 0, duration);
    cursor.style.left = percent(ms);
    if (!scrubbing) seek.value = String(ms);
    seek.setAttribute('aria-valuetext', time(ms) + ' of ' + time(duration));
    // Each lane runs independently. Inference and execution can overlap.
    for (const lane of lanes) {
      const current = lane.blocks.find(({start,end}) => start <= ms && ms < end);
      if (lane.mask) lane.mask.hidden = !current;
      if (current === lane.current) continue;
      lane.current?.element.classList.remove('current');
      current?.element.classList.add('current');
      lane.current = current;
    }
    pair.forEach(({duration: finish}, i) => {
      const panel = panels[i];
      panel.classList.toggle('complete', ms >= finish - 0.5);
      panel.querySelector('.clock span').textContent = time(Math.min(ms,finish));
    });
  }

  // Both views come from a single encoded frame, even during seeks or rate changes.
  function draw(seconds) {
    if (video.readyState < 2 || !video.videoWidth) return;
    const half = video.videoWidth/2;
    context.drawImage(video, half, 0, half, video.videoHeight, 0, 0, 536, 334);
    screen.classList.add('ready');
    // Keep fractional inference boundaries aligned to the displayed 60 fps frame.
    clock(Math.floor(seconds*60 + 1e-4)*1000/60);
  }
  if ('requestVideoFrameCallback' in video) {
    const frame = (_, metadata) => {
      if (!video.seeking) draw(video.ended ? duration / 1000 : metadata.mediaTime);
      video.requestVideoFrameCallback(frame);
    };
    video.requestVideoFrameCallback(frame);
  } else {
    const animate = () => {
      if (!video.paused) draw(video.currentTime);
      requestAnimationFrame(animate);
    };
    requestAnimationFrame(animate);
  }

  const scrub = $('.scrub');
  const ruler = $('.ruler');
  const inspect = $('.inspect');

  function ticks() {
    if (!duration) return;
    const total = duration / 1000;
    const separation = Math.max(1, Math.ceil(44 * total / ruler.clientWidth));
    ruler.replaceChildren();
    for (let s = 0; s < total; s += separation) {
      const label = document.createElement('span');
      if (s && (total - s) * ruler.clientWidth / total < 15) break;
      label.style.left = percent(s*1000);
      label.textContent = s + ' s';
      ruler.append(label);
    }
  }
  new ResizeObserver(ticks).observe(ruler);

  function loadBars() {
    inspect.hidden = true;
    lanes.length = 0;
    tracks.forEach((track,i) => {
      const {duration:end, holds, execution, inference} = pair[i];
      const calls = [], motion = [];
      lanes.push({blocks: calls, mask: i === 0 ? mask : null}, {blocks: motion});
      track.querySelector('span').textContent = time(end);
      const svg = track.querySelector('.inference svg');
      svg.setAttribute('viewBox', '0 0 ' + duration + ' 1');
      svg.replaceChildren();
      for (const [a,b] of inference) {
        const rect = document.createElementNS('http://www.w3.org/2000/svg','rect');
        rect.setAttribute('x', a);
        rect.setAttribute('width', b - a);
        rect.setAttribute('height', 1);
        svg.append(rect);
        calls.push({start:a, end:b, element:rect});
      }
      const run = track.querySelector('.run');
      run.replaceChildren();
      // Use the same denominator for all lanes, even after the shorter run ends.
      for (const [a,b] of execution) {
        const block = document.createElement('i');
        block.style.left = percent(a);
        block.style.right = percent(duration - b);
        run.append(block);
        motion.push({start:a, end:b, element:block});
      }
      for (const [a,b] of holds) {
        const wait = document.createElement('i');
        wait.className = 'hatched';
        wait.style.left = percent(a);
        wait.style.right = percent(duration - b);
        run.append(wait);
        motion.push({start:a, end:b, element:wait});
      }
    });
    ticks();
  }

  function describe(run,ms) {
    if (ms >= run.duration) return 'Complete';
    const contains = ([a,b]) => a <= ms && ms < b;
    const movement = run.execution.find(contains);
    let state = 'Waiting for model';
    if (movement) {
      const [a,,lead,brake] = movement;
      state = ms < a+lead ? 'Provisional motion' : ms < a+lead+brake ? 'Braking' : 'Executing';
    }
    const call = run.inference.find(contains);
    if (!call) return state + ' · Model idle';
    const [,,kind,turn,total,decode,clipped] = call;
    const name = kind === 'command' ? (turn ? 'Command' : 'Initial command')
      : kind === 'forecast' ? 'Forecast' : 'Update';
    return state + ' · ' + name + ' ' + total.toFixed(2) + ' ms (' + decode.toFixed(2) + ' ms decode)' + (clipped ? ' · clipped' : '');
  }

  function showInspection(e) {
    if (e.pointerType === 'touch' && !scrubbing) return;
    const rect = scrub.getBoundingClientRect();
    const x = clamp(e.clientX - rect.left, 0, rect.width);
    const ms = duration * x / rect.width;
    inspect.replaceChildren();
    const label = document.createElement('strong');
    label.textContent = 'Replay ' + (ms/1000).toFixed(3) + ' s';
    inspect.append(label);
    pair.forEach((run,i) => {
      const line = document.createElement('div');
      const name = document.createElement('b');
      name.className = i ? 'async' : 'sync';
      name.textContent = i ? 'AsyncRUA' : 'Baseline';
      line.append(name,document.createTextNode(describe(run,ms)));
      inspect.append(line);
    });
    inspect.hidden = false;
    const bounds = player.getBoundingClientRect();
    const x0 = bounds.left - rect.left;
    inspect.style.left = clamp(x-inspect.offsetWidth/2, x0, x0+bounds.width-inspect.offsetWidth) + 'px';
  }
  scrub.addEventListener('pointermove',showInspection);
  scrub.addEventListener('pointerleave',() => { inspect.hidden = true; });
  seek.addEventListener('pointerup',e => { if (e.pointerType !== 'mouse') inspect.hidden = true; });
  $('#about-time').addEventListener('click',e => {
    const note = $('#timing-info');
    note.hidden = !note.hidden;
    e.currentTarget.setAttribute('aria-expanded', String(!note.hidden));
  });

  function updatePlayback() {
    clearTimeout(restartTimer);
    restartTimer = 0;
    if (active()) {
      if (video.ended || video.currentTime >= duration/1000) video.currentTime = 0;
      video.playbackRate = Number(rate.value);
      video.play().catch(error => {
        if (error.name !== 'AbortError') { wanted = false; status(); }
      });
    } else {
      video.pause();
    }
    status();
  }

  function choose(item, initial = false) {
    index = (item + tasks.length) % tasks.length;
    const button = tasks[index];
    const {task, title, trial} = button.dataset;
    pair = measurements.replays[task];
    duration = pair[0].duration;
    tasks.forEach((tab, i) => tab.setAttribute('aria-pressed', String(i === index)));
    $('#counter').textContent = String(index+1).padStart(2, '0') + ' / ' + String(tasks.length).padStart(2,'0');
    $('#task').textContent = title;
    $('#trial').textContent = 'LIBERO-' + trial;
    video.setAttribute('aria-label', title + '. The synchronous baseline and AsyncRUA, shown on a shared simulation clock.');
    seek.max = duration;
    $('#failure').hidden = true;
    loadBars();
    clock(0);
    if (!initial || !video.getAttribute('src')) {
      const path = 'assets/replays/' + task;
      const version = '?v=' + button.dataset.version;
      if (!initial) wanted = true;
      video.pause();
      screen.classList.remove('ready');
      $$('.poster').forEach(img => img.src = path + '.jpg' + version);
      $('#failure a').href = video.src = path + '.mp4' + version;
      video.load();
      if ((!initial || button.dataset.alias === first) && location.protocol !== 'file:') {
        const url = new URL(location.href);
        url.searchParams.set('task', task);
        history.replaceState(null, '', url);
      }
      if (!initial && !modal.open && player.getBoundingClientRect().top < $('.masthead').getBoundingClientRect().bottom) {
        player.scrollIntoView({block:'start', behavior:reduced.matches ? 'instant' : 'smooth'});
      }
    }
    updatePlayback();
  }

  function replay() {
    wanted = true;
    video.currentTime = 0;
    clock(0);
    updatePlayback();
  }
  function toggle() {
    wanted = video.paused && !restartTimer;
    updatePlayback();
  }
  function stopScrub() {
    if (!scrubbing) return;
    scrubbing = false;
    if (+seek.value === duration) wanted = false;
    updatePlayback();
  }
  function expand(open) {
    const button = $('#enlarge');
    const parent = open ? modal : $('#theater');
    if (open) {
      $('#theater').style.height = player.offsetHeight + 'px';
      modal.showModal();
    }
    if (parent.moveBefore) parent.moveBefore(player, null);
    else parent.append(player);
    if (!open) {
      modal.close();
      $('#theater').style.removeProperty('height');
    }
    button.title = open ? 'Close enlarged replay' : 'Enlarge replay';
    button.setAttribute('aria-label',button.title);
    button.querySelector('use').setAttribute('href', open ? '#close' : '#expand');
    button.focus({preventScroll:true});
    updatePlayback();
  }

  video.addEventListener('loadeddata', () => draw(video.currentTime));
  video.addEventListener('seeked', () => {
    // While paused a requested time can fall between two presentation timestamps.
    // Use the current 60 fps frame rather than advancing into the next one.
    if (!video.seeking) draw(Math.floor(video.currentTime*60 + 1e-5)/60);
  });
  video.addEventListener('play', status);
  video.addEventListener('pause', status);
  video.addEventListener('error', () => { $('#failure').hidden = false; wanted = false; status(); });
  video.addEventListener('ended', () => {
    draw(duration/1000);
    if (active() && !reduced.matches) restartTimer = setTimeout(replay,1250);
    else wanted = false;
    status();
  });
  $('#prev').addEventListener('click', () => choose(index - 1));
  $('#next').addEventListener('click', () => choose(index + 1));
  tasks.forEach((tab,i) => tab.addEventListener('click', () => i === index ? replay() : choose(i)));
  seek.addEventListener('pointerdown',e => {
    scrubbing = true;
    seek.setPointerCapture(e.pointerId);
    showInspection(e);
    updatePlayback();
  });
  seek.addEventListener('lostpointercapture',stopScrub);
  seek.addEventListener('input', () => {
    if (restartTimer) {clearTimeout(restartTimer); restartTimer = 0; wanted = false;}
    video.currentTime = Number(seek.value) / 1000;
    if (video.readyState >= 2 && !video.seeking) draw(video.currentTime);
  });
  rate.addEventListener('change', () => video.playbackRate = Number(rate.value));
  screen.addEventListener('click', toggle);
  play.addEventListener('click', toggle);
  $('#reset').addEventListener('click', replay);
  $('#enlarge').addEventListener('click', () => expand(!modal.open));
  modal.addEventListener('cancel', e => {e.preventDefault(); expand(false);});
  modal.addEventListener('click', e => {
    if (e.target !== modal) return;
    const r = modal.getBoundingClientRect();
    if (e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom) expand(false);
  });
  document.addEventListener('visibilitychange',updatePlayback);
  reduced.addEventListener('change', () => { if (reduced.matches) {wanted = false; updatePlayback();} });
  const first = new URLSearchParams(location.search).get('task');
  choose(Math.max(0, tasks.findIndex(button => button.dataset.task === first || button.dataset.alias === first)), true);
  new IntersectionObserver(([entry]) => {
    visible = entry.isIntersecting;
    updatePlayback();
  }).observe(screen);
}

setupPlayer();

// The plots use every published sample. Each slider step selects one sample.
function chart(id, series, options) {
  const plot = $(id);
  const ns = 'http://www.w3.org/2000/svg';
  const make = (parent, name, attributes, label) => {
    const node = document.createElementNS(ns,name);
    Object.entries(attributes).forEach(([k,v]) => node.setAttribute(k,v));
    if (label !== undefined) node.textContent = label;
    parent.append(node);
    return node;
  };
  const svg = make(plot, 'svg', {'aria-hidden':'true'});
  const input = document.createElement('input');
  input.type = 'range';
  input.min = 0;
  input.max = series[0].length - 1;
  input.step = 1;
  input.value = options.start;
  input.setAttribute('aria-label',options.label);
  plot.append(input);
  const tones = ['var(--blue)', 'var(--orange)'];
  const left = 45, right = 18, top = 35, bottom = 30;
  let width, height, x, y, marker, tag, dots, title;
  function set(index) {
    input.value = index;
    const i = Number(input.value);
    if (!marker) return;
    const values = series.map(row => row[i]);
    const pos = x(i);
    marker.setAttribute('x1',pos);
    marker.setAttribute('x2',pos);
    dots.forEach((dot,j) => {
      dot.setAttribute('cx',pos);
      dot.setAttribute('cy',y(values[j]));
      // Keep the markers at the measured coordinates when the two speeds converge.
      if (options.holds) {
        const gap = Math.abs(y(values[0]) - y(values[1]));
        const radius = clamp((gap - 1)/2.4, 1.9, 5);
        dot.setAttribute('r',radius);
        dot.setAttribute('stroke-width',Math.min(1.8, radius*.4));
      }
    });
    const text = options.formatTime(i);
    title.textContent = text;
    tag.setAttribute('transform','translate(' + clamp(pos,35,width-35) + ' 0)');
    const results = options.update(values,i);
    input.setAttribute('aria-valuetext',text + ', Baseline ' + results[0] + ', AsyncRUA ' + results[1]);
  }
  function render() {
    width = plot.clientWidth;
    if (!width) return;
    height = Math.round(clamp(width*.46,216,278));
    const w = width-left-right, h = height-bottom-top;
    x = index => left + w*index/input.max;
    y = value => top + h * (1 - value/options.max);
    input.style.left = (left-8)+'px';
    input.style.width = (w+16)+'px';
    svg.replaceChildren();
    svg.setAttribute('viewBox','0 0 '+width+' '+height);
    if (options.holds) {
      const pattern = make(make(svg,'defs',{}),'pattern',{id:'holdLines',patternUnits:'userSpaceOnUse',width:5,height:5,patternTransform:'rotate(35)'});
      make(pattern,'rect',{width:5,height:5,fill:'#e4e4de'});
      make(pattern,'line',{x1:0,y1:0,x2:0,y2:5,stroke:'#c1c2bd','stroke-width':1.5});
      options.holds.forEach(([start,end]) => make(svg,'rect',{x:x(start),width:x(end)-x(start),y:top,height:h,fill:'url(#holdLines)'}));
    }
    options.yTicks.forEach(([v,label]) => {
      make(svg,'line',{x1:left,x2:left+w,y1:y(v),y2:y(v),stroke:v===0?'#a7aba9':'#d6d7d2','stroke-width':1});
      make(svg,'text',{x:left-9,y:y(v)+4,'text-anchor':'end'},label);
    });
    options.xTicks.forEach(([v,label]) => {
      make(svg,'text',{x:x(v),y:height-7,'text-anchor':'middle'},label);
    });
    series.forEach((values,j) => {
      const points = values.map((v,i) => x(i).toFixed(3) + ',' + y(v).toFixed(3));
      make(svg,'polyline',{points:points.join(' '),fill:'none',stroke:tones[j],'stroke-width':width>480?2.8:2.3,'stroke-linecap':'round','stroke-linejoin':'round'});
    });
    marker = make(svg,'line',{x1:0,x2:0,y1:24,y2:height-bottom,stroke:'#484e52','stroke-width':1.25,'stroke-dasharray':'3.5 3.5'});
    tag = make(svg,'g',{class:'marker'});
    make(tag,'rect',{x:-32,y:0,width:64,height:23,rx:6,fill:'#272c31'});
    title = make(tag,'text',{x:0,y:15.5,'text-anchor':'middle'});
    dots = tones.map(color => make(svg,'circle',{r:5,fill:color,stroke:'#fff','stroke-width':1.8}));
    set(input.value);
  }
  input.addEventListener('input', () => set(input.value));
  // Keep pointer tracking on the speed trace independent of the deadline control.
  if (options.holds) input.addEventListener('pointermove', e => {
    if (e.pointerType !== 'mouse' || e.buttons) return;
    const p = e.clientX - plot.getBoundingClientRect().left;
    set(Math.round(input.max * (p-left)/(width-left-right)));
  });
  render();
  new ResizeObserver(render).observe(plot);
  return {
    set,
    replace(nextSeries, axes) {
      series = nextSeries;
      options = {...options, ...axes};
      input.max = series[0].length - 1;
      input.setAttribute('aria-label', options.label);
      render();
    }
  };
}

chart('#speed-plot', measurements.speed, {
  label:'Inspect end-effector speed at elapsed time', start:measurements.detail.cursor, max:measurements.detail.yMax,
  holds:measurements.detail.holds,
  yTicks:measurements.detail.yTicks,
  xTicks:measurements.detail.axisMs.map(ms => [ms/measurements.detail.stepMs, (ms ? (ms/1000).toFixed(1) : '0')+' s']),
  formatTime: i => (i*measurements.detail.stepMs/1000).toFixed(3)+' s',
  update(values) {
    const speeds = values.map(v => v.toFixed(3) + ' m/s');
    $('#sync-speed').textContent = speeds[0];
    $('#async-speed').textContent = speeds[1];
    return speeds;
  }
});

function setupDeadlines() {
  const tabs = $$('.benchmark-pager [role=tab]');
  const presets = $$('.budgets button');
  const numbers = new Intl.NumberFormat('en-US');
  const percent = new Intl.NumberFormat('en-US', {style:'percent', minimumFractionDigits:2});
  const trials = n => numbers.format(n) + (Math.abs(n) === 1 ? ' trial' : ' trials');
  const time = i => (i/10) + ' s';
  let current = 0;
  let data = measurements.deadlines[tabs[current].dataset.benchmark];

  function axes() {
    return {
      label: 'Change ' + tabs[current].textContent + ' time limit',
      max: data.trials,
      yTicks: [0,25,50,75,100].map(p => [data.trials*p/100, p+'%'])
    };
  }

  // The overall lead can change sign even if the methods tie on common successes.
  function summary(i, delta) {
    const common = data.joint_delta[i];
    const subset = 'the ' + trials(data.joint) + ' both methods solved';
    const leader = d => d > 0 ? 'AsyncRUA' : 'Baseline';
    const prefix = 'At ' + time(i) + ', ';
    if (!delta && !common) return prefix + 'both methods had completed the same number of trials.';
    const overall = delta ? leader(delta) + ' led by ' + trials(Math.abs(delta)) : 'the methods were tied';
    let matched = 'The methods were tied';
    if (common) {
      const subject = Math.sign(common) === Math.sign(delta) ? 'The lead was ' : leader(common) + ' led by ';
      matched = subject + numbers.format(Math.abs(common));
    }
    return prefix + overall + '. ' + matched + ' on ' + subset + '.';
  }

  const deadline = chart('#success-plot', data.solved, {
    ...axes(), start:170,
    xTicks:[0,100,200,300,400].map(i => [i,time(i)]),
    formatTime:time,
    update(values,i) {
      const counts = values.map(n => numbers.format(n) + ' (' + percent.format(n/data.trials) + ')');
      $('#sync-solved').textContent = counts[0];
      $('#async-solved').textContent = counts[1];
      const delta = values[1] - values[0];
      $('#budget').textContent = (delta > 0 ? '+' : '') + trials(delta);
      $('#deadline-summary').textContent = summary(i, delta);
      presets.forEach(b => b.setAttribute('aria-pressed', String(i === Number(b.dataset.budget)*10)));
      return counts;
    }
  });

  function select(index) {
    current = (index + tabs.length) % tabs.length;
    const tab = tabs[current];
    data = measurements.deadlines[tab.dataset.benchmark];
    tabs.forEach((button, i) => {
      button.setAttribute('aria-selected', String(i === current));
      button.tabIndex = i === current ? 0 : -1;
    });
    $('#deadline-panel').setAttribute('aria-labelledby', tab.id);
    $('#trial-count').textContent = trials(data.trials);
    deadline.replace(data.solved, axes());
  }

  presets.forEach(b => b.addEventListener('click', () => deadline.set(Number(b.dataset.budget)*10)));
  $('#benchmark-prev').addEventListener('click', () => select(current-1));
  $('#benchmark-next').addEventListener('click', () => select(current+1));
  tabs.forEach((tab, i) => tab.addEventListener('click', () => select(i)));
  $('.benchmark-pager [role=tablist]').addEventListener('keydown', event => {
    const keys = {ArrowLeft:current-1, ArrowRight:current+1, Home:0, End:tabs.length-1};
    if (!Object.hasOwn(keys, event.key)) return;
    event.preventDefault();
    select(keys[event.key]);
    tabs[current].focus({preventScroll:true});
  });
}
setupDeadlines();

function setupCitation() {
  const entry = $('#bibtex-entry');
  const actions = $('.citation-actions');
  actions.hidden = false;
  actions.querySelector('button').addEventListener('click', async () => {
    let copied;
    try {
      await navigator.clipboard.writeText(entry.textContent);
      copied = true;
    } catch {
      const selection = getSelection();
      selection.selectAllChildren(entry);
      try { copied = document.execCommand('copy'); } catch { copied = false; }
      if (copied) selection.removeAllRanges();
    }
    actions.querySelector('[role=status]').textContent = copied ? 'Copied.' : 'Selected. Use your device’s Copy command.';
  });
}
setupCitation();
