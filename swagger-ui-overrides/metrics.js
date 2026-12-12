// Metrics page: polls /v1/metrics/{summary,series} and draws plain SVG charts.
// No build step and no third-party code. Chart markup is assembled from numbers
// and fixed strings only; model names always go through textContent.
(function () {
  'use strict';

  const REFRESH_MS = 10000;
  const HEIGHT = 190;
  const PAD = { top: 10, right: 10, bottom: 22, left: 52 };

  const state = { range: '24h', model: '', summary: null, series: null };
  let requestSeq = 0;
  let loading = false;

  function $(id) {
    return document.getElementById(id);
  }

  // ---------- formatting ----------

  function formatCount(n) {
    if (n < 10000) return Math.round(n).toLocaleString('en-US');
    return n.toLocaleString('en-US', { notation: 'compact', maximumFractionDigits: 1 });
  }

  function formatSpeed(n) {
    return n === null || n === undefined ? '—' : n.toFixed(n < 100 ? 1 : 0);
  }

  function formatPercent(ratio) {
    const pct = ratio * 100;
    return (pct === 0 || pct === 100 ? pct : pct.toFixed(pct < 1 ? 2 : 1)) + '%';
  }

  function formatLatency(ms) {
    if (ms === null || ms === undefined) return '—';
    return ms < 1000 ? Math.round(ms) + ' ms' : (ms / 1000).toFixed(ms < 10000 ? 2 : 1) + ' s';
  }

  function formatBucket(secs) {
    const units = [[86400, 'day'], [3600, 'hour'], [60, 'minute'], [1, 'second']];
    const unit = units.find(function (u) { return secs % u[0] === 0; });
    const n = secs / unit[0];
    return n === 1 ? unit[1] : n + ' ' + unit[1] + 's';
  }

  function formatTime(t) {
    return new Date(t * 1000).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
  }

  function formatDay(t) {
    return new Date(t * 1000).toLocaleDateString([], { month: 'short', day: 'numeric' });
  }

  function formatMoment(t) {
    return formatDay(t) + ', ' + formatTime(t);
  }

  // ---------- charts ----------

  // Round axis maximum plus its ticks: steps of 1, 2 or 5 times a power of ten.
  function axisTicks(max) {
    const rough = max / 4;
    const power = Math.pow(10, Math.floor(Math.log10(rough)));
    const step = [1, 2, 5, 10].map(function (m) { return m * power; })
      .find(function (s) { return s >= rough * 0.999; });
    const count = Math.ceil(max / step - 1e-9);
    const ticks = [];
    for (let i = 0; i <= count; i++) ticks.push(i * step);
    return ticks;
  }

  // Column with a rounded top and a square baseline.
  function column(cls, x, y, width, height) {
    if (height <= 0) return '';
    const r = Math.min(4, width / 2, height);
    return '<path class="' + cls + '" d="M' + x + ' ' + (y + height) +
      'v' + (r - height) + 'q0 ' + -r + ' ' + r + ' ' + -r +
      'h' + (width - 2 * r) + 'q' + r + ' 0 ' + r + ' ' + r +
      'v' + (height - r) + 'z"/>';
  }

  function tokenMarks(points, g) {
    return points.map(function (p, i) {
      const x = g.x(i) - g.bar / 2;
      const prompt = g.base - g.y(p.prompt_tokens);
      const completion = g.base - g.y(p.completion_tokens);
      if (prompt <= 0) return column('completion', x, g.base - completion, g.bar, completion);
      if (completion <= 0) return column('prompt', x, g.base - prompt, g.bar, prompt);
      // A 2px gap separates the segments, unless it would hide the upper one.
      const gap = completion > 4 ? 2 : 0;
      return '<rect class="prompt" x="' + x + '" y="' + (g.base - prompt) +
        '" width="' + g.bar + '" height="' + prompt + '"/>' +
        column('completion', x, g.base - prompt - completion, g.bar, completion - gap);
    }).join('');
  }

  // Buckets without samples break the line instead of reading as zero; a
  // sample with no neighbours gets a dot because it has no segment to draw.
  function speedMarks(points, g) {
    let path = '';
    let dots = '';
    points.forEach(function (p, i) {
      if (p.tokens_per_sec === null) return;
      const joined = i > 0 && points[i - 1].tokens_per_sec !== null;
      const continues = i + 1 < points.length && points[i + 1].tokens_per_sec !== null;
      path += (joined ? 'L' : 'M') + g.x(i) + ' ' + g.y(p.tokens_per_sec);
      if (!joined && !continues) {
        dots += '<circle class="speed-dot" r="4" cx="' + g.x(i) + '" cy="' + g.y(p.tokens_per_sec) + '"/>';
      }
    });
    return '<path class="speed-line" d="' + path + '"/>' + dots;
  }

  function errorRatio(p) {
    return p.http_requests > 0 ? p.errors / p.http_requests : 0;
  }

  function errorMarks(points, g) {
    return points.map(function (p, i) {
      const height = g.base - g.y(errorRatio(p));
      return column('error', g.x(i) - g.bar / 2, g.base - height, g.bar, height);
    }).join('');
  }

  const CHARTS = [
    {
      id: 'chart-tokens',
      name: 'Prompt and completion tokens over time',
      none: 'No tokens recorded in this window',
      hasData: function (p) { return p.prompt_tokens + p.completion_tokens > 0; },
      value: function (p) { return p.prompt_tokens + p.completion_tokens; },
      tick: formatCount,
      marks: tokenMarks,
      tip: function (p) {
        return [
          ['prompt', 'Prompt', formatCount(p.prompt_tokens)],
          ['completion', 'Completion', formatCount(p.completion_tokens)]
        ];
      }
    },
    {
      id: 'chart-tps',
      name: 'Median tokens per second over time',
      none: 'No speed samples in this window',
      hasData: function (p) { return p.tokens_per_sec !== null; },
      value: function (p) { return p.tokens_per_sec || 0; },
      tick: function (v) { return String(Number(v.toPrecision(3))); },
      marks: speedMarks,
      tip: function (p) {
        return [['speed', 'Tok/s', p.tokens_per_sec === null
          ? 'no samples'
          : formatSpeed(p.tokens_per_sec) + ' (' + p.tps_samples + (p.tps_samples === 1 ? ' sample)' : ' samples)')]];
      }
    },
    {
      id: 'chart-errors',
      name: 'Error rate over time, all models',
      none: 'No HTTP requests in this window',
      hasData: function (p) { return p.http_requests > 0; },
      value: errorRatio,
      ceiling: 1,
      tick: function (v) { return Number((v * 100).toPrecision(3)) + '%'; },
      marks: errorMarks,
      tip: function (p) {
        return [['error', 'Errors', p.http_requests === 0
          ? 'no requests'
          : formatPercent(errorRatio(p)) + ' (' + p.errors + ' of ' + p.http_requests + ')']];
      }
    }
  ];

  function timeLabels(points, g, windowSecs) {
    const format = windowSecs > 2 * 86400 ? formatDay : formatTime;
    const every = Math.max(1, Math.ceil(points.length / Math.max(2, Math.floor(g.width / 110))));
    let out = '';
    let previous = '';
    for (let i = Math.floor(every / 2); i < points.length; i += every) {
      const label = format(points[i].t);
      if (label !== previous) {
        out += '<text class="tick" text-anchor="middle" x="' + g.x(i) + '" y="' + (HEIGHT - 6) + '">' + label + '</text>';
      }
      previous = label;
    }
    return out;
  }

  function drawChart(chart, series) {
    const host = $(chart.id);
    const points = series.data;
    if (!points.some(chart.hasData)) {
      host.innerHTML = '<div class="chart-none">' + chart.none + '</div>';
      return;
    }

    const width = Math.max(280, host.clientWidth);
    const plotWidth = width - PAD.left - PAD.right;
    const band = plotWidth / points.length;
    const peak = Math.max.apply(null, points.map(chart.value));
    let ticks = axisTicks(peak > 0 ? peak : chart.ceiling || 1);
    if (chart.ceiling) ticks = ticks.filter(function (v) { return v <= chart.ceiling + 1e-9; });
    // Keep the peak on the plot if the ceiling removed the tick above it.
    const top = Math.max(ticks[ticks.length - 1], peak);
    const base = HEIGHT - PAD.bottom;
    const g = {
      width: plotWidth,
      base: base,
      bar: Math.min(24, Math.max(1, band - 2)),
      x: function (i) { return PAD.left + band * (i + 0.5); },
      y: function (v) { return base - (v / top) * (base - PAD.top); }
    };

    const grid = ticks.map(function (v) {
      return '<line class="grid" x1="' + PAD.left + '" x2="' + (width - PAD.right) + '" y1="' + g.y(v) + '" y2="' + g.y(v) + '"/>' +
        '<text class="tick" text-anchor="end" x="' + (PAD.left - 8) + '" y="' + (g.y(v) + 4) + '">' + chart.tick(v) + '</text>';
    }).join('');

    host.innerHTML =
      '<svg viewBox="0 0 ' + width + ' ' + HEIGHT + '" height="' + HEIGHT + '" tabindex="0" role="img" aria-label="' +
      chart.name + '. Use the left and right arrow keys to read values.">' +
      grid + timeLabels(points, g, series.window_secs) +
      '<line class="cursor" y1="' + PAD.top + '" y2="' + base + '"/>' +
      chart.marks(points, g) + '</svg>' +
      '<div class="chart-tip" role="status" hidden></div>';
    attachCursor(host, chart, series, g, band, width);
  }

  function attachCursor(host, chart, series, g, band, width) {
    const svg = host.querySelector('svg');
    const cursor = host.querySelector('.cursor');
    const tip = host.querySelector('.chart-tip');
    const points = series.data;
    let index = points.length - 1;

    function show(i) {
      index = Math.min(points.length - 1, Math.max(0, i));
      const p = points[index];
      const x = g.x(index);
      cursor.setAttribute('x1', x);
      cursor.setAttribute('x2', x);
      cursor.style.visibility = 'visible';
      tip.innerHTML = '<div class="chart-tip-time">' + formatMoment(p.t) + ' – ' +
        formatTime(p.t + series.bucket_secs) + '</div>' +
        chart.tip(p).map(function (row) {
          return '<div><i class="swatch swatch-' + row[0] + '"></i>' + row[1] + ' <strong>' + row[2] + '</strong></div>';
        }).join('');
      tip.hidden = false;
      // Sit beside the cursor, on whichever side has room.
      const onLeft = x > width / 2;
      tip.style.left = onLeft ? 'auto' : x + 10 + 'px';
      tip.style.right = onLeft ? width - x + 10 + 'px' : 'auto';
    }

    function hide() {
      cursor.style.visibility = 'hidden';
      tip.hidden = true;
    }

    svg.addEventListener('pointermove', function (e) {
      const box = svg.getBoundingClientRect();
      const x = (e.clientX - box.left) * (width / box.width);
      show(Math.floor((x - PAD.left) / band));
    });
    svg.addEventListener('pointerleave', hide);
    svg.addEventListener('focus', function () {
      if (svg.matches(':focus-visible')) show(index);
    });
    svg.addEventListener('blur', hide);
    svg.addEventListener('keydown', function (e) {
      const step = { ArrowLeft: -1, ArrowRight: 1 }[e.key];
      if (!step) return;
      e.preventDefault();
      show(index + step);
    });
  }

  // ---------- page ----------

  function setText(id, text) {
    $(id).textContent = text;
  }

  function plural(n, word) {
    return formatCount(n) + ' ' + word + (n === 1 ? '' : 's');
  }

  function renderCards(summary) {
    const none = { requests: 0, prompt_tokens: 0, completion_tokens: 0, tokens_per_sec: null, tps_samples: 0 };
    const scope = state.model
      ? summary.per_model.find(function (m) { return m.model === state.model; }) || none
      : summary;
    setText('card-requests', formatCount(scope.requests));
    setText('card-requests-note', 'with token usage recorded');
    setText('card-errors', summary.http_requests ? formatPercent(summary.error_rate) : '—');
    setText('card-errors-note', formatCount(summary.errors) + ' of ' + plural(summary.http_requests, 'HTTP request') + ', all models');
    setText('card-tokens', formatCount(scope.completion_tokens));
    setText('card-tokens-note', plural(scope.prompt_tokens, 'prompt token'));
    setText('card-tps', formatSpeed(scope.tokens_per_sec));
    setText('card-tps-note', plural(scope.tps_samples, 'sample'));
    setText('card-latency', formatLatency(summary.latency_ms_p95));
  }

  function renderModelOptions(summary) {
    const names = summary.per_model.map(function (m) { return m.model; });
    // Keep the active filter selectable when it has no traffic in this range.
    if (state.model && names.indexOf(state.model) === -1) names.push(state.model);
    names.sort();
    const select = $('metrics-model');
    const current = Array.from(select.options).slice(1).map(function (o) { return o.value; });
    if (JSON.stringify(current) !== JSON.stringify(names)) {
      select.replaceChildren(new Option('All models', ''));
      names.forEach(function (name) { select.add(new Option(name, name)); });
    }
    select.value = state.model;
  }

  function cell(text, numeric) {
    const td = document.createElement('td');
    td.textContent = text;
    if (numeric) td.className = 'num';
    return td;
  }

  function renderModelRows(summary) {
    const focused = document.activeElement && document.activeElement.dataset.model;
    const rows = summary.per_model.map(function (m) {
      const selected = m.model === state.model;
      const tr = document.createElement('tr');
      tr.className = 'model-row' + (selected ? ' selected' : '');
      tr.addEventListener('click', function () { setModel(selected ? '' : m.model); });
      const pick = document.createElement('button');
      pick.type = 'button';
      pick.className = 'model-pick';
      pick.dataset.model = m.model;
      pick.setAttribute('aria-pressed', String(selected));
      pick.textContent = m.model;
      const name = document.createElement('td');
      name.appendChild(pick);
      tr.append(
        name,
        cell(formatCount(m.requests), true),
        cell(formatCount(m.prompt_tokens), true),
        cell(formatCount(m.completion_tokens), true),
        cell(formatSpeed(m.tokens_per_sec), true)
      );
      return tr;
    });
    $('model-rows').replaceChildren.apply($('model-rows'), rows);
    // Rows are rebuilt on every refresh; don't drop the keyboard user's place.
    if (focused) {
      const again = Array.from(document.querySelectorAll('.model-pick'))
        .find(function (b) { return b.dataset.model === focused; });
      if (again) again.focus();
    }
  }

  function renderSeriesRows(series) {
    const rows = series.data.slice().reverse().map(function (p) {
      const tr = document.createElement('tr');
      tr.append(
        cell(formatMoment(p.t)),
        cell(formatCount(p.prompt_tokens), true),
        cell(formatCount(p.completion_tokens), true),
        cell(formatSpeed(p.tokens_per_sec), true),
        cell(formatCount(p.http_requests), true),
        cell(formatCount(p.errors), true)
      );
      return tr;
    });
    $('series-rows').replaceChildren.apply($('series-rows'), rows);
  }

  function renderCharts() {
    if (!state.series || $('metrics-content').hidden) return;
    CHARTS.forEach(function (chart) { drawChart(chart, state.series); });
  }

  function render() {
    const summary = state.summary;
    const empty = summary.http_requests === 0 && summary.per_model.length === 0;
    $('metrics-empty').hidden = !empty;
    $('metrics-content').hidden = empty;
    renderModelOptions(summary);
    if (empty) return;
    renderCards(summary);
    document.querySelectorAll('.bucket-label').forEach(function (el) {
      el.textContent = formatBucket(state.series.bucket_secs);
    });
    renderModelRows(summary);
    renderSeriesRows(state.series);
    renderCharts();
  }

  function fetchJson(url) {
    return fetch(url).then(function (r) {
      if (!r.ok) throw new Error(url.split('?')[0] + ' returned HTTP ' + r.status);
      return r.json();
    });
  }

  function load() {
    // Only the newest request may render: a slow reply for the previous range
    // or model must not overwrite the current one.
    const seq = ++requestSeq;
    const params = new URLSearchParams({ since: state.range });
    const summaryUrl = '/v1/metrics/summary?' + params;
    if (state.model) params.set('model', state.model);
    loading = true;
    return Promise.all([fetchJson(summaryUrl), fetchJson('/v1/metrics/series?' + params)])
      .then(function (results) {
        if (seq !== requestSeq) return;
        state.summary = results[0];
        state.series = results[1];
        render();
        $('metrics-error').hidden = true;
        setText('metrics-status', 'Updated ' + new Date().toLocaleTimeString());
      })
      .catch(function (err) {
        if (seq !== requestSeq) return;
        setText('metrics-error', 'Could not load metrics: ' + err.message +
          (state.summary ? '. Showing the last data received.' : '.'));
        $('metrics-error').hidden = false;
      })
      .finally(function () {
        if (seq === requestSeq) loading = false;
      });
  }

  function setModel(model) {
    state.model = model;
    load();
  }

  $('ranges').addEventListener('click', function (e) {
    const button = e.target.closest('[data-range]');
    if (!button) return;
    state.range = button.dataset.range;
    $('ranges').querySelectorAll('[data-range]').forEach(function (b) {
      b.classList.toggle('active', b === button);
      b.setAttribute('aria-pressed', String(b === button));
    });
    load();
  });
  $('metrics-model').addEventListener('change', function (e) { setModel(e.target.value); });
  $('metrics-auto').addEventListener('change', function (e) { if (e.target.checked) load(); });
  window.addEventListener('resize', renderCharts);
  setInterval(function () {
    if ($('metrics-auto').checked && !document.hidden && !loading) load();
  }, REFRESH_MS);

  load();
})();
