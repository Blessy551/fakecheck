/**
 * history.js — localStorage history helpers for FakeCheck v2.0
 *
 * FEAT-05: Stores up to 20 results in localStorage (persists across tabs/sessions).
 * Supports CSV export.
 */

const HISTORY_KEY = 'fakecheck_history';
const MAX_HISTORY  = 20;

/* ─────────────────────────────────────────────────────────────
   WRITE
───────────────────────────────────────────────────────────── */

/**
 * Add a new result to localStorage history.
 * @param {object} result   - The full API response object.
 * @param {string} rawText  - The original article text (for snippet).
 */
function addToHistory(result, rawText) {
  const history = getHistory();
  const entry = {
    verdict:         result.verdict,
    confidence:      result.confidence,
    confidence_tier: result.confidence_tier || 'high',
    snippet:         (rawText || '').trim().slice(0, 140),
    timestamp:       new Date().toISOString(),
  };
  history.unshift(entry);                        // newest first
  if (history.length > MAX_HISTORY) history.pop();
  try {
    localStorage.setItem(HISTORY_KEY, JSON.stringify(history));
  } catch {
    // localStorage quota exceeded — silently skip
  }
}

/* ─────────────────────────────────────────────────────────────
   READ
───────────────────────────────────────────────────────────── */

/**
 * Retrieve history array from localStorage.
 * @returns {Array}
 */
function getHistory() {
  try {
    return JSON.parse(localStorage.getItem(HISTORY_KEY) || '[]');
  } catch {
    return [];
  }
}

/* ─────────────────────────────────────────────────────────────
   RENDER
───────────────────────────────────────────────────────────── */

/**
 * Render the history list into #history-list on result.html.
 */
function renderHistory() {
  const container = document.getElementById('history-list');
  if (!container) return;

  const history = getHistory();
  if (!history.length) {
    container.innerHTML = '<div style="color:var(--color-muted);font-size:.875rem;">No history yet.</div>';
    return;
  }

  container.innerHTML = history.map((entry, i) => {
    const date = entry.timestamp ? new Date(entry.timestamp).toLocaleString() : '';
    const tierClass = entry.confidence_tier || 'high';
    return `
    <div class="history-item" id="history-item-${i}">
      <span class="history-badge ${entry.verdict.toLowerCase()}">${escapeHtml(entry.verdict)}</span>
      <div style="flex:1;min-width:0;">
        <div class="history-snippet">${escapeHtml(entry.snippet)}…</div>
        <div style="font-size:.75rem;color:var(--color-muted);margin-top:.2rem;display:flex;gap:.5rem;flex-wrap:wrap;">
          <span>${(entry.confidence * 100).toFixed(1)}% confidence</span>
          <span class="tier-pill tier-${tierClass}">${tierClass}</span>
          <span>${date}</span>
        </div>
      </div>
    </div>`;
  }).join('');
}

/* ─────────────────────────────────────────────────────────────
   CSV EXPORT (FEAT-05)
───────────────────────────────────────────────────────────── */

/**
 * Download the history as a CSV file.
 */
function exportHistoryCSV() {
  const history = getHistory();
  if (!history.length) {
    alert('No history to export yet.');
    return;
  }

  const headers = ['Timestamp', 'Verdict', 'Confidence (%)', 'Confidence Tier', 'Snippet'];
  const rows = history.map(e => [
    e.timestamp || '',
    e.verdict || '',
    e.confidence != null ? (e.confidence * 100).toFixed(1) : '',
    e.confidence_tier || '',
    (e.snippet || '').replace(/"/g, '""'),   // escape quotes
  ]);

  const csvContent = [
    headers.join(','),
    ...rows.map(r => r.map(cell => `"${cell}"`).join(',')),
  ].join('\r\n');

  const blob = new Blob([csvContent], { type: 'text/csv;charset=utf-8;' });
  const url  = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href     = url;
  link.download = `fakecheck_history_${new Date().toISOString().slice(0, 10)}.csv`;
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  URL.revokeObjectURL(url);
}

/* ─────────────────────────────────────────────────────────────
   HELPERS
───────────────────────────────────────────────────────────── */

function escapeHtml(str) {
  return String(str || '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}
