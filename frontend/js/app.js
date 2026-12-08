/**
 * app.js — FakeCheck frontend logic v2.0
 *
 * Handles:
 *   - index.html: Three-tab form (Text / PDF / URL) → POST to API → navigate to result.html
 *   - result.html: read sessionStorage → render all components including confidence_tier,
 *                  source_metadata, and cold-start UX
 *
 * Changes from v1.0:
 *   BUG-02: API_BASE auto-detects origin (empty string on Vercel, localhost on dev)
 *   FEAT-01: URL input tab handler and /api/predict/url call
 *   IMPROVE-03: three-tab UI driven by tab-bar buttons
 *   IMPROVE-06: cold-start message after 3 seconds of loading
 *   FEAT-02: confidence_tier badge and low-confidence warning on results page
 */

/* ─────────────────────────────────────────────────────────────
   CONFIG  (BUG-02 fix)
───────────────────────────────────────────────────────────── */
// Auto-detect: blank on Vercel (same-origin), localhost:8000 in dev & file://
const API_BASE = (window.location.protocol === 'file:' || window.location.hostname === 'localhost' || window.location.hostname === '127.0.0.1')
  ? 'http://localhost:8000'
  : '';

const RESULT_KEY = 'fakecheck_lastResult';
const TEXT_KEY   = 'fakecheck_lastText';

/* ─────────────────────────────────────────────────────────────
   HELPERS
───────────────────────────────────────────────────────────── */
function escapeHtml(str) {
  return String(str)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

function showError(msg) {
  const el = document.getElementById('form-error');
  if (!el) return;
  el.textContent = msg;
  el.style.display = 'block';
}

function clearError() {
  const el = document.getElementById('form-error');
  if (el) { el.textContent = ''; el.style.display = 'none'; }
}

let _coldStartTimer = null;

function showLoading(sub = 'Running ML inference…') {
  const overlay  = document.getElementById('loading-overlay');
  const subEl    = document.getElementById('loading-sub');
  const coldMsg  = document.getElementById('cold-start-msg');
  if (overlay) overlay.classList.add('active');
  if (subEl)   subEl.textContent = sub;
  if (coldMsg) coldMsg.style.display = 'none';

  // IMPROVE-06: show cold-start hint after 8 seconds (avoids false-positive on warm server)
  _coldStartTimer = setTimeout(() => {
    if (coldMsg) coldMsg.style.display = 'block';
  }, 8000);
}

function hideLoading() {
  const overlay = document.getElementById('loading-overlay');
  if (overlay) overlay.classList.remove('active');
  if (_coldStartTimer) { clearTimeout(_coldStartTimer); _coldStartTimer = null; }
}

/* ─────────────────────────────────────────────────────────────
   INDEX.HTML — TAB SWITCHING (IMPROVE-03)
───────────────────────────────────────────────────────────── */
let activeTab = 'text';

function initTabs() {
  const tabBtns = document.querySelectorAll('.tab-btn');
  if (!tabBtns.length) return;

  tabBtns.forEach(btn => {
    btn.addEventListener('click', () => {
      const tab = btn.dataset.tab;
      switchTab(tab);
    });
  });
}

function switchTab(tab) {
  activeTab = tab;

  // Update button states
  document.querySelectorAll('.tab-btn').forEach(b => {
    const isActive = b.dataset.tab === tab;
    b.classList.toggle('active', isActive);
    b.setAttribute('aria-selected', String(isActive));
  });

  // Update panel visibility
  document.querySelectorAll('.tab-panel').forEach(p => {
    p.classList.toggle('active', p.id === `panel-${tab}`);
  });

  clearError();
}

/* ─────────────────────────────────────────────────────────────
   INDEX.HTML — CHARACTER COUNTER
───────────────────────────────────────────────────────────── */
function initCharCounter() {
  const textarea  = document.getElementById('article-text');
  const counter   = document.getElementById('char-count');
  if (!textarea || !counter) return;

  textarea.addEventListener('input', () => {
    const len = textarea.value.length;
    counter.textContent = `${len.toLocaleString()} character${len !== 1 ? 's' : ''}`;
    counter.style.color = len < 20 && len > 0 ? 'var(--color-fake)' : 'var(--color-muted)';
  });
}

/* ─────────────────────────────────────────────────────────────
   INDEX.HTML — PDF UPLOAD FEEDBACK
───────────────────────────────────────────────────────────── */
function initPdfUpload() {
  const pdfInput     = document.getElementById('pdf-upload');
  const pdfLabel     = document.getElementById('pdf-label');
  const pdfLabelText = document.getElementById('pdf-label-text');
  if (!pdfInput) return;

  pdfInput.addEventListener('change', () => {
    const file = pdfInput.files[0];
    if (file) {
      pdfLabel.classList.add('has-file');
      pdfLabelText.textContent = `✓ ${file.name}`;
    } else {
      pdfLabel.classList.remove('has-file');
      pdfLabelText.textContent = 'Click to upload a PDF';
    }
  });
}

/* ─────────────────────────────────────────────────────────────
   INDEX.HTML — FORM SUBMISSION
───────────────────────────────────────────────────────────── */
const form = document.getElementById('check-form');

if (form) {
  initTabs();
  initCharCounter();
  initPdfUpload();

  form.addEventListener('submit', async (e) => {
    e.preventDefault();
    clearError();

    const submitBtn = document.getElementById('submit-btn');
    if (submitBtn) submitBtn.disabled = true;

    try {
      let result;
      let articleText = '';

      if (activeTab === 'pdf') {
        // ── PDF path ──────────────────────────────────────────
        const pdfInput = document.getElementById('pdf-upload');
        const pdfFile  = pdfInput ? pdfInput.files[0] : null;

        if (!pdfFile) {
          showError('Please select a PDF file before checking.');
          if (submitBtn) submitBtn.disabled = false;
          return;
        }
        if (pdfFile.size > 5 * 1024 * 1024) {
          showError('PDF exceeds the 5 MB limit. Please upload a smaller file.');
          if (submitBtn) submitBtn.disabled = false;
          return;
        }

        showLoading('Extracting text from PDF…');

        const formData = new FormData();
        formData.append('pdf', pdfFile);

        const res = await fetch(`${API_BASE}/api/predict/pdf`, {
          method: 'POST',
          body: formData,
        });

        if (!res.ok) {
          const err = await res.json().catch(() => ({ detail: res.statusText }));
          throw new Error(err.detail || 'PDF analysis failed.');
        }

        result      = await res.json();
        articleText = `[PDF: ${pdfFile.name}]\n\n` + (result.extracted_text || '');

      } else if (activeTab === 'url') {
        // ── URL path (FEAT-01) ─────────────────────────────────
        const urlInput = document.getElementById('article-url');
        const url      = urlInput ? urlInput.value.trim() : '';

        if (!url) {
          showError('Please enter a URL before checking.');
          if (submitBtn) submitBtn.disabled = false;
          return;
        }
        if (!url.startsWith('http://') && !url.startsWith('https://')) {
          showError('Please enter a valid URL starting with http:// or https://');
          if (submitBtn) submitBtn.disabled = false;
          return;
        }

        showLoading('Fetching and analysing article…');

        const res = await fetch(`${API_BASE}/api/predict/url`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ url }),
        });

        if (!res.ok) {
          const err = await res.json().catch(() => ({ detail: res.statusText }));
          const status = res.status;
          if (status === 429) throw new Error('Rate limit reached. Please wait a minute and try again.');
          if (status === 422) throw new Error(err.detail || 'Could not fetch or parse the URL.');
          throw new Error(err.detail || 'URL analysis failed. Please try again.');
        }

        result      = await res.json();
        articleText = result.extracted_text || url;

      } else {
        // ── Text path ─────────────────────────────────────────
        const textarea = document.getElementById('article-text');
        const rawText  = textarea ? textarea.value.trim() : '';

        if (!rawText) {
          showError('Please paste article text before checking.');
          if (submitBtn) submitBtn.disabled = false;
          return;
        }
        if (rawText.length < 20) {
          showError('Please paste at least a few sentences of text (minimum 20 characters).');
          if (submitBtn) submitBtn.disabled = false;
          return;
        }

        showLoading('Analysing article text…');

        const res = await fetch(`${API_BASE}/api/predict`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ text: rawText }),
        });

        if (!res.ok) {
          const err = await res.json().catch(() => ({ detail: res.statusText }));
          const status = res.status;
          if (status === 429) throw new Error('Rate limit reached. Please wait a minute and try again.');
          if (status === 503) throw new Error('The ML model is not loaded yet. Please try again shortly.');
          throw new Error(err.detail || 'Analysis failed. Please try again.');
        }

        result      = await res.json();
        articleText = rawText;
      }

      // Persist result + original text in sessionStorage
      sessionStorage.setItem(RESULT_KEY, JSON.stringify(result));
      sessionStorage.setItem(TEXT_KEY, articleText);

      // Add to localStorage history (FEAT-05)
      if (typeof addToHistory === 'function') {
        addToHistory(result, articleText);
      }

      // Navigate to results page
      window.location.href = 'result.html';

    } catch (err) {
      hideLoading();
      showError(err.message || 'Something went wrong. Please try again.');
      if (submitBtn) submitBtn.disabled = false;
    }
  });
}

/* ─────────────────────────────────────────────────────────────
   RESULT.HTML — RENDER RESULTS
───────────────────────────────────────────────────────────── */
const resultsRoot = document.getElementById('results-root');
const noResultMsg = document.getElementById('no-result-msg');

if (resultsRoot) {
  const raw     = sessionStorage.getItem(RESULT_KEY);
  const rawText = sessionStorage.getItem(TEXT_KEY) || '';

  if (!raw) {
    if (noResultMsg) noResultMsg.style.display = 'block';
  } else {
    resultsRoot.style.display = 'block';
    if (noResultMsg) noResultMsg.style.display = 'none';

    const result = JSON.parse(raw);
    renderResults(result, rawText);
    if (typeof renderHistory === 'function') renderHistory();
  }

  // CSV export button (FEAT-05)
  const csvBtn = document.getElementById('csv-export-btn');
  if (csvBtn && typeof exportHistoryCSV === 'function') {
    csvBtn.addEventListener('click', exportHistoryCSV);
  }
}

/* ─────────────────────────────────────────────────────────────
   RENDER HELPERS
───────────────────────────────────────────────────────────── */

function renderResults(result, rawText) {
  const {
    verdict, confidence, confidence_tier, top_words, reasoning, warning,
    source_metadata, model_scores, score_breakdown, model_metrics, word_count_breakdown
  } = result;

  // ── Verdict badge ─────────────────────────────────────────
  const badge = document.getElementById('verdict-badge');
  const icon  = document.getElementById('verdict-icon');
  const label = document.getElementById('verdict-label');

  if (badge && icon && label) {
    const isReal = verdict === 'Real';
    badge.classList.add(isReal ? 'real' : 'fake');
    icon.textContent  = isReal ? '✅' : '❌';
    label.textContent = verdict;

    document.title = `FakeCheck — ${verdict} (${(confidence * 100).toFixed(1)}%)`;
  }

  // ── Confidence tier badge (FEAT-02) ───────────────────────
  const tierBadge = document.getElementById('confidence-tier-badge');
  if (tierBadge && confidence_tier) {
    tierBadge.textContent = `${confidence_tier} confidence`;
    tierBadge.className   = `tier-badge tier-${confidence_tier}`;
    tierBadge.style.display = 'inline-block';
  }

  // ── Low confidence warning (FEAT-02) ─────────────────────
  const confWarn = document.getElementById('confidence-warning');
  if (confWarn && confidence_tier === 'low') {
    confWarn.style.display = 'flex';
  }

  // ── Confidence bar ────────────────────────────────────────
  const pct = document.getElementById('confidence-pct');
  const bar = document.getElementById('confidence-bar');

  if (pct) pct.textContent = `${(confidence * 100).toFixed(1)}%`;
  if (bar) {
    const isReal = verdict === 'Real';
    bar.classList.add(isReal ? 'real' : 'fake');
    requestAnimationFrame(() => {
      requestAnimationFrame(() => {
        bar.style.width = `${(confidence * 100).toFixed(1)}%`;
      });
    });
  }

  // ── Source metadata (URL checks only, FEAT-01) ────────────
  const metaCard    = document.getElementById('source-metadata-card');
  const metaContent = document.getElementById('source-metadata-content');
  if (metaCard && metaContent && source_metadata) {
    const { title, authors, publish_date, source_url, top_image } = source_metadata;
    let html = '';
    if (top_image) {
      html += `<img src="${escapeHtml(top_image)}" alt="Article image" class="source-image" onerror="this.style.display='none'" />`;
    }
    if (title) html += `<div class="source-title">${escapeHtml(title)}</div>`;
    if (authors && authors.length) {
      html += `<div class="source-meta">By ${escapeHtml(authors.join(', '))}</div>`;
    }
    if (publish_date) html += `<div class="source-meta">Published: ${escapeHtml(publish_date)}</div>`;
    html += `<a href="${escapeHtml(source_url)}" target="_blank" rel="noopener noreferrer" class="source-link">View original article</a>`;
    metaContent.innerHTML = html;
    metaCard.style.display = 'block';
  }

  // ── ML Internals card ──────────────────────────────────────
  renderMLInternals(model_metrics, score_breakdown, model_scores);

  // ── Word count summary ───────────────────────────────────────
  renderWordCountSummary(word_count_breakdown);

  // ── Word chips (hidden, still needed for highlight logic) ──────────
  const chipsContainer = document.getElementById('word-chips');
  if (chipsContainer && top_words && top_words.length) {
    chipsContainer.innerHTML = top_words.map(w => {
      const contrib = typeof w.contribution === 'number' ? w.contribution : (w.weight || 0);
      return `<span class="chip ${w.direction}"
        title="Coef: ${w.coef ?? '?'} | TF-IDF: ${w.tfidf ?? '?'} | Contribution: ${contrib.toFixed(4)}">
        ${escapeHtml(w.word)}
        <span class="chip-weight">${contrib.toFixed(3)}</span>
      </span>`;
    }).join('');
  } else if (chipsContainer) {
    chipsContainer.innerHTML = '<span style="color:var(--color-muted);font-size:.875rem;">No specific indicator words detected.</span>';
  }

  // ── Article text with highlights ──────────────────────────
  const display = document.getElementById('article-text-display');
  if (display && rawText) {
    const highlighted = highlightWords(rawText, top_words || [], result.highlights, result.extracted_text);
    display.innerHTML = highlighted;
  }

  // ── Reasoning ─────────────────────────────────────────────
  const reasoningEl = document.getElementById('reasoning-text');
  if (reasoningEl && reasoning) {
    reasoningEl.textContent = reasoning;
  }

  // ── Warning ───────────────────────────────────────────────
  const warningEl = document.getElementById('warning-text');
  if (warningEl && warning) {
    warningEl.textContent = warning;
  }

  // ── Model comparison consensus table ─────────────────────────────
  renderModelComparison(result.model_comparison, verdict, model_metrics);
}

/**
 * Render the ML Model Internals card.
 * Shows a comparison table of all evaluated algorithms with their metrics.
 * Highlights the selected (chosen) algorithm.
 */
function renderMLInternals(model_metrics, score_breakdown, model_scores) {
  const grid = document.getElementById('ml-outputs-grid');
  if (!grid) return;

  if (!model_metrics || !model_metrics.algorithms) {
    grid.innerHTML = '<p style="color:var(--color-muted);font-size:.875rem;">Metrics not available.</p>';
    return;
  }

  const algorithms = model_metrics.algorithms;
  const selectedName = model_metrics.selected_algorithm || '';
  const selectionReason = model_metrics.selection_reason || '';

  // Render raw model output cells if available
  let rawOutputsHtml = '';
  if (model_scores) {
    const rawLabel = model_scores.raw_label === 1 ? 'Fake (1)' : 'Real (0)';
    const labelClass = model_scores.raw_label === 1 ? 'fake' : 'real';
    const probRealPct = ((model_scores.prob_real || 0) * 100).toFixed(1);
    const probFakePct = ((model_scores.prob_fake || 0) * 100).toFixed(1);
    const decScore = typeof model_scores.decision_score === 'number' ? model_scores.decision_score.toFixed(4) : 'N/A';
    const decDir = (model_scores.decision_score || 0) > 0 ? 'Pushes Fake' : 'Pushes Real';
    const decScoreClass = (model_scores.decision_score || 0) > 0 ? 'fake' : 'real';

    rawOutputsHtml = `
      <div class="ml-output-row" style="margin-bottom:1.25rem;">
        <div class="ml-output-cell">
          <div class="ml-output-label">Raw label</div>
          <div class="ml-output-value">
            <span class="ml-label-pill ${labelClass}">${rawLabel}</span>
          </div>
        </div>

        <div class="ml-output-cell">
          <div class="ml-output-label">Probabilities</div>
          <div class="ml-output-value proba-row">
            <span class="proba-item real">Real: <strong>${probRealPct}%</strong></span>
            <span class="proba-sep">/</span>
            <span class="proba-item fake">Fake: <strong>${probFakePct}%</strong></span>
          </div>
        </div>

        <div class="ml-output-cell">
          <div class="ml-output-label">Decision score</div>
          <div class="ml-output-value">
            <span class="ml-decision-score ${decScoreClass}">${decScore}</span>
            <span class="ml-decision-dir">${decDir}</span>
          </div>
        </div>
      </div>
    `;
  }

  // Build table rows
  const rows = algorithms.map(algo => {
    const isSelected = algo.selected || algo.name === selectedName;
    const selectedClass = isSelected ? 'algo-row-selected' : '';
    const badge = isSelected
      ? '<span class="algo-chosen-badge">(used for this article)</span>'
      : '';
    return `
      <tr class="${selectedClass}">
        <td class="algo-name-cell">${escapeHtml(algo.name)} ${badge}</td>
        <td class="algo-metric-cell">${(algo.accuracy  * 100).toFixed(2)}%</td>
        <td class="algo-metric-cell">${(algo.precision * 100).toFixed(2)}%</td>
        <td class="algo-metric-cell">${(algo.recall    * 100).toFixed(2)}%</td>
        <td class="algo-metric-cell algo-f1-cell">${(algo.f1 * 100).toFixed(2)}%</td>
      </tr>`;
  }).join('');

  grid.innerHTML = `
    ${rawOutputsHtml}
    <div class="algo-table-wrap">
      <table class="algo-metrics-table">
        <thead>
          <tr>
            <th class="algo-name-cell">Algorithm</th>
            <th class="algo-metric-cell">Accuracy</th>
            <th class="algo-metric-cell">Precision</th>
            <th class="algo-metric-cell">Recall</th>
            <th class="algo-metric-cell algo-f1-cell">F1</th>
          </tr>
        </thead>
        <tbody>${rows}</tbody>
      </table>
    </div>
  `;

  // Score breakdown bars
  if (score_breakdown) {
    const sbEl   = document.getElementById('score-breakdown');
    const sbBody = document.getElementById('breakdown-body');
    const sbBars = document.getElementById('breakdown-bars');
    if (!sbEl) return;

    const realPush = score_breakdown.shown_words_real_push || 0;
    const fakePush = score_breakdown.shown_words_fake_push || 0;
    const total    = Math.max(realPush + fakePush, 0.0001);
    const realPct  = ((realPush / total) * 100).toFixed(1);
    const fakePct  = ((fakePush / total) * 100).toFixed(1);

    sbBars.innerHTML = `
      <div class="breakdown-bar-row">
        <span class="breakdown-bar-label real">Real push</span>
        <div class="breakdown-bar-track">
          <div class="breakdown-bar-fill real" id="sb-bar-real" style="width:0%"></div>
        </div>
        <span class="breakdown-bar-val">${realPush.toFixed(4)}</span>
      </div>
      <div class="breakdown-bar-row">
        <span class="breakdown-bar-label fake">Fake push</span>
        <div class="breakdown-bar-track">
          <div class="breakdown-bar-fill fake" id="sb-bar-fake" style="width:0%"></div>
        </div>
        <span class="breakdown-bar-val">${fakePush.toFixed(4)}</span>
      </div>
    `;

    sbEl.style.display = 'block';
    // Animate bars after paint
    requestAnimationFrame(() => {
      requestAnimationFrame(() => {
        const sbReal = document.getElementById('sb-bar-real');
        const sbFake = document.getElementById('sb-bar-fake');
        if (sbReal) sbReal.style.width = `${realPct}%`;
        if (sbFake) sbFake.style.width = `${fakePct}%`;
      });
    });
  }
}

/**
 * Render the keyword signal summary:
 * Shows count of real-pushing vs fake-pushing keywords across the ENTIRE article.
 */
function renderWordCountSummary(word_count_breakdown) {
  const container = document.getElementById('word-count-summary');
  if (!container) return;

  if (!word_count_breakdown) {
    container.innerHTML = '<p style="color:var(--color-muted);font-size:.875rem;">Keyword breakdown not available.</p>';
    return;
  }

  const realCount  = word_count_breakdown.real_word_count  || 0;
  const fakeCount  = word_count_breakdown.fake_word_count  || 0;
  const totalCount = word_count_breakdown.total_known_words || (realCount + fakeCount);

  const realPct = totalCount > 0 ? ((realCount / totalCount) * 100).toFixed(1) : '0.0';
  const fakePct = totalCount > 0 ? ((fakeCount / totalCount) * 100).toFixed(1) : '0.0';

  // Render at width:0 first, then animate via RAF (matches confidence bar behaviour)
  container.innerHTML = `
    <div class="wc-summary">
      <div class="wc-stat real">
        <span class="wc-icon">✅</span>
        <div class="wc-info">
          <span class="wc-count">${realCount}</span>
          <span class="wc-label">Real-signal words</span>
          <span class="wc-pct">${realPct}%</span>
        </div>
      </div>
      <div class="wc-divider">↔️</div>
      <div class="wc-stat fake">
        <span class="wc-icon">❌</span>
        <div class="wc-info">
          <span class="wc-count">${fakeCount}</span>
          <span class="wc-label">Fake-signal words</span>
          <span class="wc-pct">${fakePct}%</span>
        </div>
      </div>
    </div>
    <div class="wc-bar-wrap">
      <div class="wc-bar-track">
        <div class="wc-bar-fill real" id="wc-bar-real" style="width:0%"></div>
        <div class="wc-bar-fill fake" id="wc-bar-fake" style="width:0%"></div>
      </div>
      <div class="wc-bar-labels">
        <span class="wc-bar-label real">${realPct}% Real</span>
        <span class="wc-bar-label fake">${fakePct}% Fake</span>
      </div>
    </div>
    <p class="wc-note">These counts cover <strong>all ${totalCount} recognised vocabulary words</strong> found in the article body.</p>
  `;
  // Animate bars after paint
  requestAnimationFrame(() => {
    requestAnimationFrame(() => {
      const rBar = document.getElementById('wc-bar-real');
      const fBar = document.getElementById('wc-bar-fake');
      if (rBar) rBar.style.width = `${realPct}%`;
      if (fBar) fBar.style.width = `${fakePct}%`;
    });
  });
}

/**
 * Return HTML string with top_words wrapped in <mark> tags.
 * Matches whole words, case-insensitive.
 */
function highlightWords(text, topWords, spans, sourceText) {
  // Preferred path: the backend sends character spans for each top term,
  // already mapped from cleaned/lemmatised terms (incl. word pairs) back to
  // the original text. Offsets are Python code points, so index by code point.
  if (Array.isArray(spans)) {
    const cps = Array.from(text);
    let offset = 0;
    let usable = true;
    if (sourceText && sourceText !== text) {
      // PDF results are shown with a "[PDF: name]" prefix before the text the model saw
      if (text.endsWith(sourceText)) offset = cps.length - Array.from(sourceText).length;
      else usable = false;
    }
    if (usable) {
      let out = '';
      let pos = 0;
      spans.forEach(sp => {
        const start = sp.start + offset;
        const end   = sp.end + offset;
        if (start < pos || end > cps.length) return;
        const cls = sp.direction === 'real' ? 'highlight-real' : 'highlight-fake';
        out += escapeHtml(cps.slice(pos, start).join(''));
        out += `<mark class="${cls}" title="${escapeHtml(sp.word)}">${escapeHtml(cps.slice(start, end).join(''))}</mark>`;
        pos = end;
      });
      return out + escapeHtml(cps.slice(pos).join(''));
    }
  }

  // Fallback for older backends that don't send spans: exact single-word match
  if (!topWords || !topWords.length) return escapeHtml(text);

  const wordMap = {};
  topWords.forEach(w => { wordMap[w.word.toLowerCase()] = w.direction; });

  const escaped = escapeHtml(text);

  // Sort words longest-first to avoid partial match issues
  const words = Object.keys(wordMap).sort((a, b) => b.length - a.length);

  let result = escaped;
  words.forEach(word => {
    const dir = wordMap[word];
    const cls = dir === 'real' ? 'highlight-real' : 'highlight-fake';
    const regex = new RegExp(`\\b(${escapeRegex(word)})\\b`, 'gi');
    result = result.replace(regex, `<mark class="${cls}">$1</mark>`);
  });

  return result;
}

function escapeRegex(str) {
  return str.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
}

/**
 * Render the model consensus card.
 * Prepends a Logistic Regression (primary) row, then adds one row per
 * secondary model returned by the backend in `model_comparison`.
 */
/**
 * Render the model consensus card.
 * Always shows at least the primary Logistic Regression row.
 * If secondary models ran, their rows are appended.
 * FIX-3: Card now shows even when secondary models aren't loaded.
 */
function renderModelComparison(modelComparison, primaryVerdict, modelMetrics) {
  const card    = document.getElementById('model-comparison-card');
  const tbody   = document.getElementById('model-comparison-tbody');
  if (!card || !tbody) return;

  // Pull LR confidence from model_metrics if available
  let lrConf = undefined;
  if (modelMetrics && modelMetrics.algorithms) {
    const lrAlgo = modelMetrics.algorithms.find(a => a.name === 'Logistic Regression');
    if (lrAlgo) lrConf = lrAlgo.f1; // show F1 as proxy when proba unavailable
  }

  // Always build the primary LR row
  const primaryRow = {
    name: 'Logistic Regression (primary)',
    verdict: primaryVerdict,
    confidence: lrConf,
    agrees_with_primary: true,
    isPrimary: true
  };

  const secModels = modelComparison || [];
  const allModels = [primaryRow].concat(secModels);

  tbody.innerHTML = '';
  allModels.forEach(m => {
    const isFake       = m.verdict === 'Fake';
    const verdictColor = isFake ? 'var(--color-fake)' : 'var(--color-real)';
    const agreeIcon    = m.isPrimary ? '\u2014' : (m.agrees_with_primary ? '\u2713' : '\u2717');
    const agreeColor   = m.agrees_with_primary ? 'var(--color-real)' : 'var(--color-fake)';
    const confStr      = m.confidence !== undefined
      ? (m.isPrimary ? `F1 ${(m.confidence * 100).toFixed(1)}%` : `${(m.confidence * 100).toFixed(1)}%`)
      : '\u2014';

    const tr = document.createElement('tr');
    tr.style.borderTop = '0.5px solid var(--color-border-tertiary)';
    if (m.isPrimary) tr.style.fontWeight = '600';
    tr.innerHTML = `
      <td style="padding:8px 0;">${escapeHtml(m.name)}</td>
      <td style="padding:8px 6px; text-align:center; color:${verdictColor}; font-weight:500;">${escapeHtml(m.verdict)}</td>
      <td style="padding:8px 6px; text-align:center;">${confStr}</td>
      <td style="padding:8px 6px; text-align:center; color:${agreeColor}; font-weight:500;">${agreeIcon}</td>
    `;
    tbody.appendChild(tr);
  });

  card.style.display = 'block';
}
