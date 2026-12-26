(() => {
  const $ = (id) => document.getElementById(id);

  // Elements
  const navButtons = document.querySelectorAll(".nav-btn");
  const views = document.querySelectorAll(".view");
  const brandHome = $("brandHome");

  const heroQuote = $("heroQuote");
  const heroQuoteText = $("heroQuoteText");
  const heroQuoteAuthor = $("heroQuoteAuthor");

  // Predictor elements
  const predictForm = $("predictForm");
  const predictInput = $("predictInput");
  const predictBtn = $("predictBtn");
  const predictExample = $("predictExample");
  const suggestionsList = $("suggestionsList");
  const clearPredictBtn = $("clearPredictBtn");
  const liveStatus = $("liveStatus");
  const liveStatusText = $("liveStatusText");
  const modeTag = $("modeTag");

  // Generator elements
  const generateForm = $("generateForm");
  const generateInput = $("generateInput");
  const generateBtn = $("generateBtn");
  const generateExample = $("generateExample");
  const genLengthSelect = $("genLengthSelect");
  const generatedQuoteText = $("generatedQuoteText");
  const generatedQuoteAttr = $("generatedQuoteAttr");
  const copyQuoteBtn = $("copyQuoteBtn");
  const regenerateBtn = $("regenerateBtn");
  const downloadBtn = $("downloadBtn");

  // Quotes library elements
  const quoteSearchInput = $("quoteSearchInput");
  const quoteSearchBtn = $("quoteSearchBtn");
  const authorChips = $("authorChips");
  const quotesGrid = $("quotesGrid");
  const prevPageBtn = $("prevPageBtn");
  const nextPageBtn = $("nextPageBtn");
  const pageInfo = $("pageInfo");

  const toastEl = $("toast");

  // State
  let debounceTimer = null;
  let predictAbort = null;
  let currentSuggestions = [];
  let selectedIndex = -1;
  let currentGeneratedQuote =
    "Knowledge is the key to progress, and curiosity is the engine of discovery.";
  let currentGeneratedSeed = "";
  let quotePage = 1;
  let quoteAuthor = "";
  let quotesLoaded = false;
  let toastTimer = null;

  function showToast(msg) {
    toastEl.textContent = msg;
    toastEl.classList.add("show");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => toastEl.classList.remove("show"), 2200);
  }

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  // ========== NAVIGATION ==========
  function switchView(viewName) {
    navButtons.forEach((btn) =>
      btn.classList.toggle("active", btn.dataset.view === viewName)
    );
    views.forEach((v) => v.classList.toggle("active", v.id === `view-${viewName}`));
    if (viewName === "quotes" && !quotesLoaded) {
      loadQuotes();
    }
  }

  navButtons.forEach((btn) => {
    btn.addEventListener("click", () => switchView(btn.dataset.view));
  });

  brandHome.addEventListener("click", (e) => {
    e.preventDefault();
    switchView("home");
  });

  // ========== HERO ROTATING QUOTE ==========
  heroQuote.addEventListener("click", async () => {
    try {
      const res = await fetch("/api/featured-quote");
      const data = await res.json();
      heroQuoteText.innerHTML = `<span class="q-mark">“</span>${escapeHtml(data.quote)}<span class="q-mark">”</span>`;
      heroQuoteAuthor.textContent = `— ${data.author}`;
    } catch {
      /* ignore transient error */
    }
  });

  // ========== REAL-TIME NEXT WORD PREDICTOR ==========
  function setLiveBadge(text, typing = false) {
    liveStatusText.textContent = text;
    liveStatus.classList.toggle("typing", typing);
  }

  function renderEmptySuggestions(messageHtml) {
    currentSuggestions = [];
    selectedIndex = -1;
    modeTag.hidden = true;
    suggestionsList.innerHTML = `<li class="empty-suggestions">${messageHtml}</li>`;
  }

  function renderSuggestions(data) {
    const items = data.suggestions || [];
    currentSuggestions = items;
    selectedIndex = -1;

    if (data.mode === "completion" && data.partial_word) {
      modeTag.textContent = `Completing “${data.partial_word}”`;
      modeTag.hidden = false;
    } else {
      modeTag.hidden = true;
    }

    if (typeof data.latency_ms === "number") {
      setLiveBadge(`Live · ${data.latency_ms.toFixed(1)} ms`, false);
    } else {
      setLiveBadge("Real-time", false);
    }

    if (!items.length) {
      if (data.mode === "empty") {
        renderEmptySuggestions(
          `Start typing a quote above to see <strong>real-time LSTM</strong> next-word recommendations.`
        );
      } else {
        renderEmptySuggestions(
          `No close vocabulary match yet. Try words like <strong>science</strong>, <strong>knowledge</strong>, <strong>life</strong>, or <strong>love</strong>.`
        );
      }
      return;
    }

    const partial = data.partial_word || "";
    suggestionsList.innerHTML = items
      .map((item, idx) => {
        const conf = Number(item.confidence || 0).toFixed(1);
        const badgeClass =
          item.confidence >= 40 ? "" : item.confidence >= 12 ? "mid" : "low";
        let wordHtml = escapeHtml(item.word);
        if (partial && item.word.toLowerCase().startsWith(partial.toLowerCase())) {
          const head = escapeHtml(item.word.slice(0, partial.length));
          const tail = escapeHtml(item.word.slice(partial.length));
          wordHtml = `<span class="completion-prefix">${head}</span>${tail}`;
        }
        return `
          <li
            class="suggestion-item"
            role="option"
            data-index="${idx}"
            data-word="${escapeHtml(item.word)}"
            data-completion="${item.is_completion ? "1" : "0"}"
            tabindex="0"
          >
            <span class="suggestion-word">${wordHtml}</span>
            <span class="suggestion-meta">
              <span class="conf-badge ${badgeClass}">${conf}%</span>
              <span class="chevron" aria-hidden="true">›</span>
            </span>
          </li>
        `;
      })
      .join("");

    suggestionsList.querySelectorAll(".suggestion-item").forEach((el) => {
      el.addEventListener("click", () => acceptSuggestion(el));
      el.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          acceptSuggestion(el);
        }
      });
    });
  }

  function acceptSuggestion(el) {
    const word = el.dataset.word;
    const isCompletion = el.dataset.completion === "1";
    let val = predictInput.value;

    if (isCompletion) {
      // Replace the partial trailing token with the chosen complete word
      const parts = val.trimEnd().split(/\s+/);
      parts[parts.length - 1] = word;
      val = parts.join(" ") + " ";
    } else {
      val = val.trimEnd() + (val.trim().length ? " " : "") + word + " ";
    }

    predictInput.value = val;
    predictInput.focus();
    fetchPredictions(val, true);
  }

  async function fetchPredictions(text, immediate = false) {
    if (predictAbort) {
      predictAbort.abort();
    }
    const trimmed = text.trim();
    if (!trimmed) {
      setLiveBadge("Real-time", false);
      renderEmptySuggestions(
        `Start typing a quote above to see <strong>real-time LSTM</strong> next-word recommendations.`
      );
      return;
    }

    predictAbort = new AbortController();
    setLiveBadge("Predicting…", true);
    if (immediate) predictBtn.disabled = false;

    try {
      const res = await fetch(
        `/api/predict?text=${encodeURIComponent(text)}&k=5`,
        { signal: predictAbort.signal }
      );
      if (!res.ok) throw new Error("Prediction request failed");
      const data = await res.json();
      renderSuggestions(data);
    } catch (err) {
      if (err.name === "AbortError") return;
      setLiveBadge("Offline", false);
      renderEmptySuggestions("Unable to fetch predictions right now.");
    }
  }

  // Real-time typing listener (fast 110ms debounce!)
  predictInput.addEventListener("input", () => {
    clearTimeout(debounceTimer);
    const val = predictInput.value;
    if (!val.trim()) {
      fetchPredictions("", true);
      return;
    }
    setLiveBadge("Typing…", true);
    debounceTimer = setTimeout(() => fetchPredictions(val), 110);
  });

  // Keyboard navigation for suggestions (ArrowDown / ArrowUp / Tab)
  predictInput.addEventListener("keydown", (e) => {
    const items = suggestionsList.querySelectorAll(".suggestion-item");
    if (!items.length) return;

    if (e.key === "ArrowDown") {
      e.preventDefault();
      selectedIndex = (selectedIndex + 1) % items.length;
      items.forEach((el, i) => el.classList.toggle("selected", i === selectedIndex));
    } else if (e.key === "ArrowUp") {
      e.preventDefault();
      selectedIndex = (selectedIndex - 1 + items.length) % items.length;
      items.forEach((el, i) => el.classList.toggle("selected", i === selectedIndex));
    } else if (e.key === "Tab" && items.length > 0) {
      e.preventDefault();
      const target = selectedIndex >= 0 ? items[selectedIndex] : items[0];
      acceptSuggestion(target);
    } else if (e.key === "Enter" && selectedIndex >= 0 && items[selectedIndex]) {
      e.preventDefault();
      acceptSuggestion(items[selectedIndex]);
    }
  });

  predictForm.addEventListener("submit", (e) => {
    e.preventDefault();
    clearTimeout(debounceTimer);
    fetchPredictions(predictInput.value, true);
  });

  predictExample.addEventListener("click", () => {
    predictInput.value = "Science is";
    predictInput.focus();
    fetchPredictions("Science is", true);
  });

  clearPredictBtn.addEventListener("click", () => {
    clearTimeout(debounceTimer);
    predictInput.value = "";
    predictInput.focus();
    fetchPredictions("", true);
  });

  // ========== QUOTE GENERATOR ==========
  async function runGenerate(seed, temperature = 0.0) {
    const phrase = (seed || "").trim();
    if (!phrase) {
      generateInput.focus();
      showToast("Enter a topic or starting phrase first.");
      return;
    }

    currentGeneratedSeed = phrase;
    const nWords = parseInt(genLengthSelect.value, 10) || 16;

    generateBtn.disabled = true;
    regenerateBtn.disabled = true;
    generatedQuoteText.classList.add("loading");

    try {
      const res = await fetch("/api/generate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          seed: phrase,
          n_words: nWords,
          temperature,
        }),
      });
      if (!res.ok) throw new Error("Generation failed");
      const data = await res.json();
      currentGeneratedQuote = data.quote;
      generatedQuoteText.textContent = `“${data.quote}”`;
      generatedQuoteAttr.textContent = data.known_seed
        ? `— Inspired by great minds`
        : `— Try another starting phrase`;
    } catch {
      showToast("Could not generate quote. Please try again.");
    } finally {
      generateBtn.disabled = false;
      regenerateBtn.disabled = false;
      generatedQuoteText.classList.remove("loading");
    }
  }

  generateForm.addEventListener("submit", (e) => {
    e.preventDefault();
    runGenerate(generateInput.value, 0.0);
  });

  generateExample.addEventListener("click", () => {
    generateInput.value = "On the importance of knowledge";
    generateInput.focus();
    runGenerate("On the importance of knowledge", 0.35);
  });

  regenerateBtn.addEventListener("click", () => {
    const seed = generateInput.value.trim() || currentGeneratedSeed || "Knowledge is";
    if (!generateInput.value.trim()) generateInput.value = seed;
    runGenerate(seed, 0.78);
  });

  copyQuoteBtn.addEventListener("click", async () => {
    const text = `“${currentGeneratedQuote}” — Inspired by great minds`;
    try {
      await navigator.clipboard.writeText(text);
      showToast("Quote copied to clipboard!");
    } catch {
      showToast("Copy failed — select the quote text manually.");
    }
  });

  // Download quote as styled parchment PNG card
  downloadBtn.addEventListener("click", () => {
    const canvas = document.createElement("canvas");
    const w = 1200;
    const h = 675;
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext("2d");

    const drawCard = (bgImg) => {
      // Cosmic border frame
      ctx.fillStyle = "#081226";
      ctx.fillRect(0, 0, w, h);

      const pad = 42;
      ctx.save();
      ctx.beginPath();
      ctx.roundRect(pad, pad, w - pad * 2, h - pad * 2, 20);
      ctx.clip();
      if (bgImg) {
        ctx.drawImage(bgImg, pad, pad, w - pad * 2, h - pad * 2);
      } else {
        const g = ctx.createLinearGradient(0, 0, w, h);
        g.addColorStop(0, "#f7ebd0");
        g.addColorStop(1, "#e8d29c");
        ctx.fillStyle = g;
        ctx.fillRect(pad, pad, w - pad * 2, h - pad * 2);
      }
      ctx.restore();

      // Gold border
      ctx.strokeStyle = "#dfc077";
      ctx.lineWidth = 4;
      ctx.beginPath();
      ctx.roundRect(pad, pad, w - pad * 2, h - pad * 2, 20);
      ctx.stroke();

      // Header label
      ctx.fillStyle = "#6c5529";
      ctx.font = '600 24px "Playfair Display", Georgia, serif';
      ctx.textAlign = "center";
      ctx.fillText("WISDOMWORDS  •  GENERATED QUOTE", w / 2, 130);

      // Word-wrap quote
      ctx.fillStyle = "#191510";
      ctx.font = 'italic 500 44px "Playfair Display", Georgia, serif';
      const words = `“${currentGeneratedQuote}”`.split(" ");
      const lines = [];
      let line = "";
      const maxTextWidth = w - 240;
      for (const word of words) {
        const test = line ? `${line} ${word}` : word;
        if (ctx.measureText(test).width > maxTextWidth && line) {
          lines.push(line);
          line = word;
        } else {
          line = test;
        }
      }
      if (line) lines.push(line);

      const lineHeight = 62;
      const startY = h / 2 - ((lines.length - 1) * lineHeight) / 2 + 12;
      lines.forEach((ln, idx) => ctx.fillText(ln, w / 2, startY + idx * lineHeight));

      // Attribution
      ctx.fillStyle = "#3c3120";
      ctx.font = '600 26px "Cormorant Garamond", Georgia, serif';
      ctx.fillText("— Inspired by great minds", w / 2, h - 115);

      const link = document.createElement("a");
      link.download = "wisdomwords-quote.png";
      link.href = canvas.toDataURL("image/png");
      link.click();
      showToast("Quote card downloaded!");
    };

    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => drawCard(img);
    img.onerror = () => drawCard(null);
    img.src = "/static/images/parchment_bg.jpg";
  });

  // ========== QUOTES LIBRARY ==========
  async function loadQuotes() {
    const q = quoteSearchInput.value.trim();
    const params = new URLSearchParams({
      q,
      author: quoteAuthor,
      page: String(quotePage),
      limit: "10",
    });
    quotesGrid.innerHTML = `<div class="empty-suggestions" style="grid-column: 1 / -1;">Loading quotes…</div>`;
    try {
      const res = await fetch(`/api/quotes?${params.toString()}`);
      const data = await res.json();
      quotesLoaded = true;
      quotePage = data.page;
      pageInfo.textContent = `Page ${data.page} of ${data.total_pages} (${data.total.toLocaleString()} quotes)`;
      prevPageBtn.disabled = data.page <= 1;
      nextPageBtn.disabled = data.page >= data.total_pages;

      if (!data.quotes.length) {
        quotesGrid.innerHTML = `<div class="empty-suggestions" style="grid-column: 1 / -1;">No quotes matched your search.</div>`;
        return;
      }

      quotesGrid.innerHTML = data.quotes
        .map((item) => {
          const starter = item.quote.split(/\s+/).slice(0, 4).join(" ");
          return `
            <div class="library-quote-card">
              <p class="library-quote-text">“${escapeHtml(item.quote)}”</p>
              <div class="library-quote-footer">
                <span class="library-quote-author">— ${escapeHtml(item.author)}</span>
                <div class="library-actions">
                  <button type="button" class="mini-btn" data-action="predict" data-seed="${escapeHtml(starter)}">Predict</button>
                  <button type="button" class="mini-btn" data-action="generate" data-seed="${escapeHtml(starter)}">Generate</button>
                </div>
              </div>
            </div>
          `;
        })
        .join("");

      quotesGrid.querySelectorAll(".mini-btn").forEach((btn) => {
        btn.addEventListener("click", () => {
          const seed = btn.dataset.seed;
          switchView("home");
          if (btn.dataset.action === "predict") {
            predictInput.value = seed;
            predictInput.focus();
            fetchPredictions(seed, true);
          } else {
            generateInput.value = seed;
            runGenerate(seed, 0.35);
          }
        });
      });
    } catch {
      quotesGrid.innerHTML = `<div class="empty-suggestions" style="grid-column: 1 / -1;">Could not load quotes.</div>`;
    }
  }

  quoteSearchBtn.addEventListener("click", () => {
    quotePage = 1;
    loadQuotes();
  });

  quoteSearchInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      e.preventDefault();
      quotePage = 1;
      loadQuotes();
    }
  });

  authorChips.querySelectorAll(".chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      authorChips.querySelectorAll(".chip").forEach((c) => c.classList.remove("active"));
      chip.classList.add("active");
      quoteAuthor = chip.dataset.author || "";
      quotePage = 1;
      loadQuotes();
    });
  });

  prevPageBtn.addEventListener("click", () => {
    if (quotePage > 1) {
      quotePage -= 1;
      loadQuotes();
    }
  });

  nextPageBtn.addEventListener("click", () => {
    quotePage += 1;
    loadQuotes();
  });

  // ========== INITIAL DEMO STATE ==========
  // Pre-populate with "Science is" so the initial view immediately mirrors the reference design
  predictInput.value = "Science is";
  fetchPredictions("Science is", true);
})();
