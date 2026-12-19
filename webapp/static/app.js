/* Diffuzer Studio frontend — talks to the local stdlib inference API. */
(() => {
  'use strict';

  const $ = (selector, root = document) => root.querySelector(selector);
  const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

  const DOMAIN_LABELS = {
    physics: 'Physics',
    mathematics: 'Mathematics',
    chemistry: 'Chemistry',
    biology: 'Biology',
    engineering: 'Engineering',
    earth_space: 'Earth & space',
  };

  const STYLE_LABELS = {
    diagram: 'Diagram',
    scientific_illustration: 'Scientific illustration',
    plot: 'Plot',
    molecular_structure: 'Molecular structure',
    micrograph: 'Micrograph',
  };

  const STAGE_LABELS = {
    queued: 'Waiting in line',
    encoding: 'Reading the prompt',
    sampling: 'Refining the latent field',
    decoding: 'Decoding pixels',
    saving: 'Finishing up',
    done: 'Complete',
  };

  // ------------------------------------------------------------- DOM handles
  const promptField = $('#promptField');
  const promptEl = $('#prompt');
  const charCountEl = $('#charCount');
  const clearPromptBtn = $('#clearPrompt');
  const stepsEl = $('#steps');
  const stepsOut = $('#stepsOut');
  const guidanceEl = $('#guidance');
  const guidanceOut = $('#guidanceOut');
  const seedEl = $('#seed');
  const randomSeedBtn = $('#randomSeed');
  const createBtn = $('#createBtn');
  const createLabel = $('#createLabel');
  const enginePill = $('#enginePill');
  const engineLabel = $('#engineLabel');

  const viewport = $('#viewport');
  const stateIdle = $('#stateIdle');
  const stateRunning = $('#stateRunning');
  const stateDone = $('#stateDone');
  const stateError = $('#stateError');
  const stageSize = $('#stageSize');
  const stageSeed = $('#stageSeed');
  const latentPreview = $('#latentPreview');
  const progressRing = $('#progressRing');
  const ringValue = $('#ringValue');
  const progressFill = $('#progressFill');
  const progressPct = $('#progressPct');
  const stageLabel = $('#stageLabel');
  const stepFraction = $('#stepFraction');
  const elapsedLabel = $('#elapsedLabel');
  const runningPrompt = $('#runningPrompt');
  const resultImage = $('#resultImage');
  const doneBadge = $('#doneBadge');
  const expandBtn = $('#expandBtn');
  const errorMessage = $('#errorMessage');
  const errorDismissBtn = $('#errorDismiss');
  const resultEyebrow = $('#resultEyebrow');
  const resultPrompt = $('#resultPrompt');
  const resultActions = $('#resultActions');
  const downloadBtn = $('#downloadBtn');
  const copySeedBtn = $('#copySeedBtn');
  const copySeedLabel = $('#copySeedLabel');

  const galleryGrid = $('#galleryGrid');
  const galleryCount = $('#galleryCount');

  const lightbox = $('#lightbox');
  const lightboxClose = $('#lightboxClose');
  const lightboxImage = $('#lightboxImage');
  const lightboxTitle = $('#lightboxTitle');
  const lightboxPrompt = $('#lightboxPrompt');
  const lightboxDate = $('#lightboxDate');
  const lightboxMeta = $('#lightboxMeta');
  const lightboxDownload = $('#lightboxDownload');

  const toastEl = $('#toast');
  const liveRegion = $('#liveRegion');

  const app = {
    engine: 'loading',
    ready: false,
    busy: false,
    activeJobId: null,
    currentJob: null,
    lastPreview: null,
    lastStage: null,
    pollToken: 0,
    elapsedTimer: null,
    statusTimer: null,
    toastTimer: null,
    serverElapsed: 0,
    elapsedStamp: 0,
    gallery: [],
    lastFocused: null,
  };

  // ---------------------------------------------------------------- helpers
  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }

  function prettyDomain(value) {
    return DOMAIN_LABELS[value] || String(value || '—');
  }

  function prettyStyle(value) {
    return STYLE_LABELS[value] || String(value || '—');
  }

  function formatDate(unixSeconds) {
    if (!unixSeconds) return '—';
    const date = new Date(unixSeconds * 1000);
    if (Number.isNaN(date.getTime())) return '—';
    return `${date.toLocaleDateString(undefined, { month: 'short', day: 'numeric' })} · ${date.toLocaleTimeString(
      undefined,
      { hour: 'numeric', minute: '2-digit' }
    )}`;
  }

  function toast(message) {
    toastEl.textContent = message;
    toastEl.classList.add('is-visible');
    clearTimeout(app.toastTimer);
    app.toastTimer = setTimeout(() => toastEl.classList.remove('is-visible'), 2600);
  }

  async function copyText(text) {
    try {
      if (navigator.clipboard && navigator.clipboard.writeText) {
        await navigator.clipboard.writeText(text);
        return true;
      }
    } catch (_) {
      /* fall through to legacy path */
    }
    try {
      const ta = document.createElement('textarea');
      ta.value = text;
      ta.setAttribute('readonly', '');
      ta.style.position = 'fixed';
      ta.style.opacity = '0';
      document.body.appendChild(ta);
      ta.select();
      const ok = document.execCommand('copy');
      ta.remove();
      return ok;
    } catch (_) {
      return false;
    }
  }

  // ------------------------------------------------------------- form inputs
  function syncRange(input, output, formatter) {
    const min = Number(input.min);
    const max = Number(input.max);
    const value = Number(input.value);
    const pct = max > min ? ((value - min) / (max - min)) * 100 : 0;
    input.style.setProperty('--pct', `${pct}%`);
    output.textContent = formatter(value);
  }

  function syncPrompt() {
    const length = promptEl.value.length;
    charCountEl.textContent = String(length);
    clearPromptBtn.hidden = length === 0;
    promptField.classList.remove('has-error');
  }

  function nudgePrompt(message) {
    promptField.classList.remove('has-error');
    // Restart the shake animation if it was already applied.
    void promptField.offsetWidth;
    promptField.classList.add('has-error');
    toast(message);
    promptEl.focus();
  }

  function randomSeed() {
    return Math.floor(Math.random() * 2_000_000_000);
  }

  promptEl.addEventListener('input', syncPrompt);

  clearPromptBtn.addEventListener('click', () => {
    promptEl.value = '';
    syncPrompt();
    promptEl.focus();
  });

  document.querySelectorAll('.idea-chip').forEach((chip) => {
    chip.addEventListener('click', () => {
      promptEl.value = chip.dataset.prompt || '';
      syncPrompt();
      promptEl.focus();
      promptEl.setSelectionRange(promptEl.value.length, promptEl.value.length);
    });
  });

  stepsEl.addEventListener('input', () => syncRange(stepsEl, stepsOut, (v) => String(Math.round(v))));
  guidanceEl.addEventListener('input', () =>
    syncRange(guidanceEl, guidanceOut, (v) => v.toFixed(1))
  );

  randomSeedBtn.addEventListener('click', () => {
    seedEl.value = String(randomSeed());
    seedEl.focus();
    seedEl.select();
  });

  // ------------------------------------------------------------ engine status
  function updateCreateButton() {
    createBtn.classList.toggle('is-busy', app.busy);
    if (app.busy) {
      createBtn.disabled = true;
      createLabel.textContent = 'Generating…';
    } else if (!app.ready) {
      createBtn.disabled = true;
      createLabel.textContent = app.engine === 'error' ? 'Engine offline' : 'Warming engine…';
    } else {
      createBtn.disabled = false;
      createLabel.textContent = 'Create image';
    }
  }

  function renderEngineStatus(status) {
    app.engine = status.engine || 'error';
    app.ready = app.engine === 'ready';
    enginePill.dataset.state = app.engine;
    if (app.engine === 'ready') {
      const info = status.model || {};
      engineLabel.textContent = `Engine ready · ${String(status.device || 'cpu').toUpperCase()}`;
      enginePill.title = `${info.name || 'Diffuzer v1'} ${info.source || 'EMA'} · step ${
        info.step ? Number(info.step).toLocaleString('en-US') : '—'
      }`;
    } else if (app.engine === 'loading') {
      engineLabel.textContent = 'Warming engine';
      enginePill.title = 'Loading Diffuzer v1, T5 and the VAE into memory';
    } else {
      engineLabel.textContent = 'Engine offline';
      enginePill.title = status.engine_error || 'The local inference engine is unavailable';
    }
    updateCreateButton();
    scheduleStatus(app.engine === 'loading' ? 700 : 15000);

    if (app.ready && status.queue && status.queue.active_job_id && !app.busy) {
      resumeJob(status.queue.active_job_id);
    }
  }

  function scheduleStatus(delay) {
    clearTimeout(app.statusTimer);
    app.statusTimer = setTimeout(refreshStatus, delay);
  }

  async function refreshStatus() {
    try {
      const res = await fetch('/api/status', { cache: 'no-store' });
      if (!res.ok) throw new Error(`Status ${res.status}`);
      const status = await res.json();
      renderEngineStatus(status);
    } catch (_) {
      app.engine = 'error';
      app.ready = false;
      enginePill.dataset.state = 'error';
      engineLabel.textContent = 'Engine unreachable';
      updateCreateButton();
      scheduleStatus(2500);
    }
  }

  // -------------------------------------------------------------- stage views
  function showStage(name) {
    viewport.dataset.state = name;
    stateIdle.hidden = name !== 'idle';
    stateRunning.hidden = name !== 'running';
    stateDone.hidden = name !== 'done';
    stateError.hidden = name !== 'error';
  }

  function setProgress(fraction) {
    const pct = Math.max(0, Math.min(100, Number(fraction) * 100 || 0));
    progressRing.style.setProperty('--p', pct.toFixed(2));
    ringValue.textContent = String(Math.round(pct));
    progressFill.style.width = `${pct.toFixed(2)}%`;
    progressPct.textContent = `${Math.round(pct)}%`;
  }

  function tickElapsed() {
    const elapsed = app.serverElapsed + (performance.now() - app.elapsedStamp) / 1000;
    elapsedLabel.textContent = `${Math.max(0, elapsed).toFixed(1)}s`;
  }

  function startElapsedClock(initialSeconds = 0) {
    app.serverElapsed = Number(initialSeconds) || 0;
    app.elapsedStamp = performance.now();
    elapsedLabel.textContent = `${app.serverElapsed.toFixed(1)}s`;
    clearInterval(app.elapsedTimer);
    app.elapsedTimer = setInterval(tickElapsed, 100);
  }

  function stopElapsedClock() {
    clearInterval(app.elapsedTimer);
    app.elapsedTimer = null;
  }

  function syncElapsedFromJob(seconds) {
    if (typeof seconds !== 'number' || Number.isNaN(seconds)) return;
    app.serverElapsed = Math.max(0, seconds);
    app.elapsedStamp = performance.now();
    elapsedLabel.textContent = `${app.serverElapsed.toFixed(1)}s`;
  }

  function enterRunning(jobLike) {
    app.currentJob = null;
    app.lastPreview = null;
    app.lastStage = null;
    stopElapsedClock();
    showStage('running');

    const steps = Number(jobLike.steps) || 18;
    const seed = jobLike.seed;
    stageSize.textContent = '256 × 256';
    stageSeed.textContent = `seed ${seed === undefined || seed === null ? '—' : seed}`;
    resultEyebrow.textContent = 'In progress';
    resultPrompt.textContent = jobLike.prompt || '';
    resultActions.hidden = true;

    runningPrompt.textContent = jobLike.prompt || '';
    stageLabel.textContent = jobLike.guided
      ? 'Preparing sketch + prompt'
      : STAGE_LABELS.encoding;
    stepFraction.textContent = `00 / ${String(steps).padStart(2, '0')}`;
    latentPreview.hidden = true;
    latentPreview.removeAttribute('src');
    setProgress(0);
    startElapsedClock(0);
    liveRegion.textContent = 'Generation started.';
  }

  function renderJob(job) {
    if (!job) return;
    if (job.status === 'running') {
      if (job.seed !== undefined && job.seed !== null) {
        stageSeed.textContent = `seed ${job.seed}`;
      }
      const steps = Number(job.steps) || 0;
      const step = Number(job.step) || 0;
      setProgress(job.progress || 0);
      let label = STAGE_LABELS[job.stage] || 'Working';
      if (job.guided && job.stage === 'sampling') label = 'Refining the shape sketch';
      if (job.guided && job.stage === 'encoding') label = 'Preparing sketch + prompt';
      stageLabel.textContent = label;
      stepFraction.textContent = `${String(step).padStart(2, '0')} / ${String(steps).padStart(2, '0')}`;
      syncElapsedFromJob(job.elapsed_s);

      if (job.latent_preview && job.latent_preview !== app.lastPreview) {
        app.lastPreview = job.latent_preview;
        latentPreview.src = job.latent_preview;
        latentPreview.hidden = false;
      }
      if (job.stage !== app.lastStage) {
        app.lastStage = job.stage;
        liveRegion.textContent = label;
      }
    } else if (job.status === 'queued') {
      stageLabel.textContent = STAGE_LABELS.queued;
      liveRegion.textContent = STAGE_LABELS.queued;
    }
  }

  function finishJob(job) {
    stopElapsedClock();
    app.busy = false;
    app.activeJobId = null;
    app.currentJob = job;
    updateCreateButton();
    latentPreview.hidden = true;

    const elapsed = Number(job.elapsed_s) || 0;
    stageSize.textContent = `${job.width || 256} × ${job.height || 256}`;
    stageSeed.textContent = `seed ${job.seed}`;
    doneBadge.textContent = `Rendered · ${elapsed.toFixed(1)}s`;
    resultEyebrow.textContent = `${job.guided ? 'Sketch-guided · ' : ''}${
      job.steps
    } steps · guidance ${Number(job.guidance_scale).toFixed(1)} · ${prettyDomain(
      job.domain
    )} / ${prettyStyle(job.style)}`;
    resultPrompt.textContent = job.prompt;
    resultActions.hidden = false;
    downloadBtn.href = job.image_url;
    downloadBtn.setAttribute('download', `diffuzer-${job.seed}.png`);
    copySeedLabel.textContent = 'Copy seed';

    resultImage.onerror = () => {
      failJob('The generated image could not be loaded from the studio.');
    };
    resultImage.onload = () => {
      resultImage.onerror = null;
    };
    resultImage.src = `${job.image_url}?v=${Date.now()}`;
    resultImage.alt = `Generated image: ${job.prompt}`;

    showStage('done');
    setProgress(1);
    liveRegion.textContent = 'Image ready.';
    toast('Image ready — saved to your archive.');
    refreshGallery();
  }

  function failJob(message) {
    stopElapsedClock();
    app.busy = false;
    app.activeJobId = null;
    updateCreateButton();
    latentPreview.hidden = true;
    const text = message || 'Something snagged. Try again in a moment.';
    errorMessage.textContent = text;
    resultEyebrow.textContent = 'Interrupted';
    resultPrompt.textContent = text;
    resultActions.hidden = true;
    showStage('error');
    liveRegion.textContent = `Generation failed. ${text}`;
  }

  async function trackJob(jobId) {
    const token = ++app.pollToken;
    let failures = 0;
    while (app.activeJobId === jobId && app.pollToken === token) {
      try {
        const res = await fetch(`/api/jobs/${encodeURIComponent(jobId)}`, { cache: 'no-store' });
        if (!res.ok) {
          if (res.status === 404) throw new Error('This generation job could not be found.');
          throw new Error('Could not read the job status.');
        }
        const job = await res.json();
        failures = 0;
        if (app.activeJobId !== jobId || app.pollToken !== token) return;
        app.currentJob = job;
        if (job.status === 'done') {
          finishJob(job);
          return;
        }
        if (job.status === 'error') {
          failJob(job.error || 'Generation failed.');
          return;
        }
        renderJob(job);
      } catch (err) {
        failures += 1;
        if (failures >= 4) {
          failJob(err && err.message ? err.message : 'Lost connection to the studio.');
          return;
        }
      }
      await sleep(140);
    }
  }

  async function resumeJob(jobId) {
    if (app.busy) return;
    app.busy = true;
    app.activeJobId = jobId;
    updateCreateButton();
    try {
      const res = await fetch(`/api/jobs/${encodeURIComponent(jobId)}`, { cache: 'no-store' });
      if (!res.ok) throw new Error('This generation job could not be found.');
      const job = await res.json();
      if (job.status === 'done') {
        // Show the already completed image without restarting anything.
        app.busy = false;
        app.activeJobId = null;
        finishJob(job);
        return;
      }
      if (job.status === 'error') {
        failJob(job.error || 'Generation failed.');
        return;
      }
      enterRunning(job);
      renderJob(job);
      await trackJob(jobId);
    } catch (err) {
      failJob(err && err.message ? err.message : 'Could not resume the active job.');
    }
  }

  // ------------------------------------------------------------- submit flow
  async function handleSubmit(event) {
    if (event) event.preventDefault();
    if (app.busy) return;

    if (!app.ready) {
      if (app.engine === 'loading') toast('The engine is still warming up.');
      else {
        toast('The engine is offline. Retrying…');
        refreshStatus();
      }
      return;
    }

    const prompt = promptEl.value.replace(/\s+/g, ' ').trim();
    if (!prompt) {
      nudgePrompt('Write a prompt first.');
      return;
    }

    const seedText = seedEl.value.trim();
    let seed = null;
    if (seedText !== '') {
      seed = Number(seedText);
      if (!Number.isInteger(seed) || seed < 0 || seed > 2147483647) {
        toast('Seed must be a whole number from 0 to 2,147,483,647.');
        seedEl.focus();
        seedEl.select();
        return;
      }
    }

    const payload = {
      prompt,
      domain: $('#domain').value,
      style: $('#style').value,
      seed,
      steps: Number(stepsEl.value),
      guidance_scale: Number(guidanceEl.value),
    };

    app.busy = true;
    app.activeJobId = null;
    updateCreateButton();
    enterRunning({ prompt, seed: seed === null ? '—' : seed, steps: payload.steps });

    try {
      const res = await fetch('/api/generate', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      let data = null;
      try {
        data = await res.json();
      } catch (_) {
        /* response may not be JSON */
      }
      if (!res.ok) {
        throw new Error((data && data.error) || `Could not start generation (${res.status}).`);
      }
      app.activeJobId = data.job_id;
      if (data.seed !== undefined && data.seed !== null) {
        seedEl.value = String(data.seed);
        stageSeed.textContent = `seed ${data.seed}`;
      }
      await trackJob(data.job_id);
    } catch (err) {
      failJob(err && err.message ? err.message : 'Could not start generation.');
    }
  }

  $('#composer').addEventListener('submit', handleSubmit);

  document.addEventListener('keydown', (event) => {
    if ((event.metaKey || event.ctrlKey) && event.key === 'Enter') {
      if (!lightbox.hidden) return;
      event.preventDefault();
      if (!app.busy) handleSubmit();
      return;
    }
    if (event.key === 'Escape' && !lightbox.hidden) {
      closeLightbox();
    }
  });

  errorDismissBtn.addEventListener('click', () => {
    showStage('idle');
    stageSize.textContent = '256 × 256';
    stageSeed.textContent = 'seed —';
    resultEyebrow.textContent = 'Awaiting prompt';
    resultPrompt.textContent = 'Your generated image and its recipe will show up here.';
    resultActions.hidden = true;
    promptEl.focus();
  });

  expandBtn.addEventListener('click', () => {
    if (app.currentJob && app.currentJob.image_url) openLightbox(app.currentJob);
  });

  copySeedBtn.addEventListener('click', async () => {
    if (!app.currentJob) return;
    const ok = await copyText(String(app.currentJob.seed));
    if (ok) {
      copySeedLabel.textContent = 'Copied';
      toast(`Seed ${app.currentJob.seed} copied`);
      setTimeout(() => {
        if (copySeedLabel) copySeedLabel.textContent = 'Copy seed';
      }, 1800);
    } else {
      toast('Could not copy the seed — select it manually.');
    }
  });

  // ----------------------------------------------------------------- gallery
  function emptyGallery() {
    const empty = el('div', 'gallery-empty');
    const icon = el('div', 'empty-icon');
    icon.innerHTML =
      '<svg viewBox="0 0 20 20" aria-hidden="true"><rect x="2.5" y="3.5" width="15" height="13" rx="2.5"/><circle cx="7.2" cy="8.2" r="1.4"/><path d="M3.5 14l4-3.8 3.4 3 2.5-2.2 3.1 3"/></svg>';
    empty.append(
      icon,
      el('strong', null, 'Nothing here yet'),
      el('span', null, 'Your first creation will land in this archive.')
    );
    return empty;
  }

  function galleryCard(item, index) {
    const card = el('button', 'gallery-card');
    card.type = 'button';
    card.style.animationDelay = `${Math.min(index, 8) * 45}ms`;
    card.setAttribute('aria-label', `View generated image: ${item.prompt}`);

    const thumb = el('div', 'gallery-thumb');
    const img = document.createElement('img');
    img.src = item.image_url;
    img.alt = item.prompt || 'Generated image';
    img.loading = 'lazy';
    img.decoding = 'async';
    thumb.appendChild(img);

    const info = el('div', 'gallery-info');
    const prompt = el('p', 'gallery-prompt', item.prompt || 'Untitled');
    const meta = el('div', 'gallery-meta');
    meta.append(
      el('span', null, `${item.guided ? 'Guided · ' : ''}${item.steps || '—'} steps`),
      el('span', null, `seed ${item.seed}`)
    );
    info.append(prompt, meta);
    card.append(thumb, info);
    card.addEventListener('click', () => openLightbox(item));
    return card;
  }

  function renderGallery() {
    const count = app.gallery.length;
    galleryCount.textContent = `${count} ${count === 1 ? 'image' : 'images'}`;
    galleryGrid.replaceChildren();
    if (count === 0) {
      galleryGrid.appendChild(emptyGallery());
      return;
    }
    const frag = document.createDocumentFragment();
    app.gallery.forEach((item, index) => frag.appendChild(galleryCard(item, index)));
    galleryGrid.appendChild(frag);
  }

  async function refreshGallery() {
    try {
      const res = await fetch('/api/gallery', { cache: 'no-store' });
      if (!res.ok) return;
      const data = await res.json();
      app.gallery = Array.isArray(data.items) ? data.items : [];
      renderGallery();
    } catch (_) {
      /* keep whatever is already rendered */
    }
  }

  // ---------------------------------------------------------------- lightbox
  function openLightbox(item) {
    if (!item || !item.image_url) return;
    app.lastFocused = document.activeElement;
    lightboxImage.src = item.image_url;
    lightboxImage.alt = item.prompt ? `Generated image: ${item.prompt}` : 'Generated image';
    lightboxTitle.textContent = `${prettyDomain(item.domain)} · ${prettyStyle(item.style)}`;
    lightboxPrompt.textContent = item.prompt || 'Untitled';
    lightboxDate.textContent = formatDate(item.created_unix);

    lightboxMeta.replaceChildren();
    const fields = [
      ['Seed', item.seed],
      ['Steps', item.steps],
      ['Guidance', Number(item.guidance_scale).toFixed(1)],
      ['Render time', `${(Number(item.elapsed_s) || 0).toFixed(1)}s`],
      ['Domain', prettyDomain(item.domain)],
      ['Style', prettyStyle(item.style)],
      ['Size', `${item.width || 256} × ${item.height || 256}`],
      ['Model', `v1 EMA · ${Math.round(Number(item.model_step || 30000) / 1000)}k`],
      ['Method', item.guided ? 'Sketch-guided' : 'Text-to-image'],
      ['Guide', item.guided ? (item.guide && item.guide.shape) || 'shape' : '—'],
    ];
    fields.forEach(([label, value]) => {
      const wrap = document.createElement('div');
      const dt = document.createElement('dt');
      dt.textContent = label;
      const dd = document.createElement('dd');
      dd.textContent = String(value);
      dd.title = String(value);
      wrap.append(dt, dd);
      lightboxMeta.appendChild(wrap);
    });

    lightboxDownload.href = item.image_url;
    lightboxDownload.setAttribute('download', `diffuzer-${item.seed}.png`);
    lightbox.hidden = false;
    document.body.classList.add('no-scroll');
    lightboxClose.focus({ preventScroll: true });
  }

  function closeLightbox() {
    if (lightbox.hidden) return;
    lightbox.hidden = true;
    document.body.classList.remove('no-scroll');
    if (app.lastFocused && typeof app.lastFocused.focus === 'function') {
      app.lastFocused.focus({ preventScroll: true });
    }
  }

  lightboxClose.addEventListener('click', closeLightbox);
  lightbox.querySelector('[data-close-lightbox]').addEventListener('click', closeLightbox);

  // -------------------------------------------------------------------- boot
  syncRange(stepsEl, stepsOut, (v) => String(Math.round(v)));
  syncRange(guidanceEl, guidanceOut, (v) => v.toFixed(1));
  syncPrompt();
  updateCreateButton();
  refreshStatus();
  refreshGallery();
})();
