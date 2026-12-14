/* Wordfix: the same algorithm as src/model.py, in the browser. */

const state = { model: null, tab: "check", lastCheck: null };
const $ = (id) => document.getElementById(id);
const esc = (v) => String(v == null ? "" : v).replace(/[&<>"']/g, (c) => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));

const WORD_RE = /[a-z]+(?:'[a-z]+)?/gi;
const ALPHABET = "abcdefghijklmnopqrstuvwxyz'";

function edits1(word) {
  const out = new Set();
  for (let i = 0; i <= word.length; i++) {
    const a = word.slice(0, i), b = word.slice(i);
    if (b.length > 0) out.add(a + b.slice(1));                        // delete
    if (b.length > 1) out.add(a + b[1] + b[0] + b.slice(2));          // transpose
    if (b.length > 0) for (const c of ALPHABET) out.add(a + c + b.slice(1));   // replace
    for (const c of ALPHABET) out.add(a + c + b);                     // insert
  }
  return out;
}

class Model {
  constructor(payload) {
    this.meta = payload.meta;
    this.unigram = payload.unigram;
    this.bigram = new Map(Object.entries(payload.bigram).map(([w, row]) => [w, row]));
    this.vocab = new Set(Object.keys(this.unigram));
    this.total = Object.values(this.unigram).reduce((a, b) => a + b, 0);
  }
  known(word) { return this.vocab.has(word); }
  candidates(word) {
    const found = [];
    for (const c of edits1(word)) if (this.vocab.has(c)) found.push(c);
    if (found.length === 0 && word.length <= 5) {
      for (const first of edits1(word)) for (const second of edits1(first)) if (this.vocab.has(second)) found.push(second);
    }
    return [...new Set(found)];
  }
  logUnigram(word) { return Math.log(((this.unigram[word] || 0) + 0.5) / (this.total + 0.5 * this.vocab.size)); }
  logContext(prev, word) {
    const row = prev ? this.bigram.get(prev) : null;
    if (row) {
      let total = 0;
      for (const [, c] of row) total += c;
      let count = 0;
      for (const [w, c] of row) if (w === word) count = c;
      return Math.log((count + 0.1) / (total + 0.1 * this.vocab.size));
    }
    return this.logUnigram(word);
  }
  correct(word, prev, k = 3, useContext = true) {
    if (this.vocab.has(word)) return [];
    const scored = this.candidates(word).map((c) => {
      const pWord = this.logUnigram(c);
      const score = useContext ? pWord + this.logContext(prev, c) : pWord;
      return { word: c, score, pWord, pCtx: useContext ? this.logContext(prev, c) : null, count: this.unigram[c] };
    });
    scored.sort((a, b) => (b.score - a.score) || a.word.localeCompare(b.word));
    return scored.slice(0, k);
  }
  predict(prev, k = 6) {
    const row = prev ? this.bigram.get(prev) : null;
    if (row) {
      let total = 0;
      for (const [, c] of row) total += c;
      return row.map(([w, c]) => ({ word: w, p: c / total })).sort((a, b) => b.p - a.p || a.word.localeCompare(b.word)).slice(0, k);
    }
    return Object.entries(this.unigram).map(([w, c]) => ({ word: w, p: c / this.total }))
      .sort((a, b) => b.p - a.p || a.word.localeCompare(b.word)).slice(0, k);
  }
}

async function boot() {
  try {
    const payload = await (await fetch("assets/model.json")).json();
    state.model = new Model(payload);
    $("loading").style.display = "none";
    const fromHash = (location.hash || "").replace("#", "");
    if (["check", "predict", "method"].includes(fromHash)) setTab(fromHash, false);
    else render();
  } catch (e) {
    $("loading").innerHTML = `<b>The model did not load.</b> <span class="muted">${esc(e.message)}</span>`;
  }
}

function setTab(tab, remember = true) {
  state.tab = tab;
  if (remember && location.hash !== "#" + tab) history.replaceState(null, "", "#" + tab);
  document.querySelectorAll("#nav button").forEach((b) => b.classList.toggle("on", b.dataset.tab === tab));
  document.querySelectorAll("section.tab").forEach((s) => { s.hidden = s.id !== tab; });
  render();
}

function render() {
  if (!state.model) return;
  if (state.tab === "check") renderCheck();
  else if (state.tab === "predict") renderPredict();
  else renderMethod();
}

/* ---------- Check ---------- */

function analyse(text) {
  const words = [];
  let m;
  WORD_RE.lastIndex = 0;
  while ((m = WORD_RE.exec(text)) !== null) {
    words.push({ word: m[0].toLowerCase(), shown: m[0], start: m.index, end: m.index + m[0].length });
  }
  const flags = [];
  let prev = null;
  for (const w of words) {
    if (!state.model.known(w.word)) {
      flags.push({ ...w, prev, suggestions: state.model.correct(w.word, prev, 3) });
    }
    prev = w.word;
  }
  return { words, flags };
}

function renderCheck() {
  const text = $("text").value;
  const { flags } = analyse(text);
  const known = analyse(text).words.length - flags.length;
  $("check-out").innerHTML = `
    <div class="stats">
      <div class="s"><div class="n">${flags.length}</div><div class="l">words not in the model</div></div>
      <div class="s"><div class="n">${known}</div><div class="l">words recognised</div></div>
      <div class="s"><div class="n">${state.model.vocab.size.toLocaleString()}</div><div class="l">vocabulary</div></div>
    </div>
    ${flags.length ? flags.map((f, i) => `
      <div class="flag">
        <div class="flag-head"><code>${esc(f.shown)}</code> <span class="muted">after “${esc(f.prev || "—")}”</span></div>
        <div class="chips">${f.suggestions.map((s, j) => `<button class="chip ${j === 0 ? "best" : ""}" data-fix="${i}" data-to="${esc(s.word)}">${esc(s.word)}</button>`).join("") || `<span class="muted">no candidate in the vocabulary</span>`}</div>
        ${f.suggestions.length ? `<details><summary class="muted">why these</summary><table class="why"><thead><tr><th>candidate</th><th>count</th><th>log P(word)</th><th>log P(word | previous)</th><th>total</th></tr></thead><tbody>
          ${f.suggestions.map((s) => `<tr><td><code>${esc(s.word)}</code></td><td>${s.count}</td><td>${s.pWord.toFixed(2)}</td><td>${s.pCtx == null ? "—" : s.pCtx.toFixed(2)}</td><td><b>${s.score.toFixed(2)}</b></td></tr>`).join("")}
        </tbody></table></details>` : ""}
      </div>`).join("") : `<div class="panel ok">Nothing to correct: every word here is in the model's vocabulary.</div>`}`;
  document.querySelectorAll("[data-fix]").forEach((b) => b.onclick = () => {
    const f = flags[Number(b.dataset.fix)];
    const before = $("text").value.slice(0, f.start);
    const after = $("text").value.slice(f.end);
    $("text").value = before + b.dataset.to + after;
    renderCheck();
  });
}

/* ---------- Predict ---------- */

function renderPredict() {
  const word = ($("seed").value || "").trim().toLowerCase();
  const known = word && state.model.known(word);
  const preds = state.model.predict(word || null, 8);
  $("predict-out").innerHTML = `
    <div class="panel">
      <h2>Next word after “${esc(word || "—")}”</h2>
      ${word && !known ? `<p class="muted">“${esc(word)}” is not in the vocabulary, so this is the unigram backoff: the model's most common words.</p>` : ""}
      <div class="chips big">${preds.map((p) => `<span class="chip static">${esc(p.word)} <span class="p">${(p.p * 100).toFixed(1)}%</span></span>`).join("")}</div>
      <p class="muted">Bigram counts from the training split, add-nothing: the percentage is the share of times that word followed “${esc(word || "—")}” in the corpus.</p>
    </div>`;
}

/* ---------- Method ---------- */

function renderMethod() {
  const m = state.model.meta;
  const e = m.eval;
  $("method-out").innerHTML = `
    <div class="panel">
      <h2>What this is</h2>
      <p>Two things a typing assistant needs, trained on public-domain books: a spelling corrector for words the model does not know, and a next-word predictor. Both run in this page, in JavaScript, from a 1.3 MB model file. No server and no API key.</p>
    </div>
    <div class="panel">
      <h2>Data</h2>
      <p class="muted">${m.books.length} Project Gutenberg books (${m.books.join(", ")}), ${m.train_tokens.toLocaleString()} training words and ${m.heldout_tokens.toLocaleString()} held-out words. Each book's last 10% is held out, so no held-out sentence was seen in training. Vocabulary: ${m.vocabulary.toLocaleString()} words seen at least ${m.min_count} times.</p>
    </div>
    <div class="panel">
      <h2>Evaluation</h2>
      <p class="muted">Every 7th held-out word was corrupted with one random single-character error (delete, transpose, replace or insert) and the model was asked to correct it, given the true previous word. ${e.checked.toLocaleString()} corruptions, seed ${m.seed}.</p>
      <div class="scroll"><table>
        <thead><tr><th>ranker</th><th>top-1 correct</th><th>top-3 correct</th></tr></thead>
        <tbody>
          <tr><td>unigram probability alone</td><td>${e.unigram_top1}%</td><td>${e.unigram_top3}%</td></tr>
          <tr><td><b>unigram × bigram context</b></td><td><b>${e.context_top1}%</b></td><td><b>${e.context_top3}%</b></td></tr>
        </tbody>
      </table></div>
      <p class="muted">The context factor is worth ${(e.context_top1 - e.unigram_top1).toFixed(2)} points at top-1 on this test. Both numbers are high because the corruption is one edit and most candidates are unambiguous; a real typo distribution is messier.</p>
      <h3>Where it still misses</h3>
      <div class="scroll"><table><thead><tr><th>typed</th><th>should be</th><th>suggested</th></tr></thead><tbody>
        ${(e.misses || []).map((x) => `<tr><td><code>${esc(x.typed)}</code></td><td><code>${esc(x.expected)}</code></td><td><code>${esc((x.suggested || []).join(", "))}</code></td></tr>`).join("")}
      </tbody></table></div>
    </div>
    <div class="panel">
      <h2>Limits</h2>
      <ul class="limits">
        <li>Only words outside the vocabulary are checked. A real word used in the wrong place (their/there) is left alone.</li>
        <li>One edit at a time, plus two edits for words of five letters or fewer. Longer two-error words get no suggestion.</li>
        <li>Nineteenth-century fiction: the vocabulary is period English, so modern names and jargon are flagged.</li>
        <li>The next-word model is a bigram with unigram backoff, not a neural language model. It has no idea of the sentence beyond the previous word.</li>
        <li>The evaluation corrupts words mechanically. It measures this corrector on that noise, not on real typing.</li>
      </ul>
    </div>`;
}

document.querySelectorAll("#nav button").forEach((b) => b.onclick = () => setTab(b.dataset.tab));
window.addEventListener("hashchange", () => {
  const t = (location.hash || "").replace("#", "");
  if (["check", "predict", "method"].includes(t) && t !== state.tab) setTab(t, false);
});
$("text").addEventListener("input", () => { clearTimeout(state.debounce); state.debounce = setTimeout(renderCheck, 250); });
$("seed").addEventListener("input", () => { clearTimeout(state.debounce2); state.debounce2 = setTimeout(renderPredict, 200); });
boot();
