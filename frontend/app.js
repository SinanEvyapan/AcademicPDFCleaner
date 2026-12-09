(() => {
  "use strict";

  const state = {
    files: [],
    activeFileId: null,
    settingsByFile: {},
    customOverridesByFile: {},
    defaultSettings: null,
    activeJobId: null,
    eventSource: null,
    pollTimer: null,
    previewZoom: 1.0,
    previewPan: { x: 0, y: 0 },
  };

  const $ = (id) => document.getElementById(id);

  function formatBytes(bytes) {
    if (!Number.isFinite(bytes) || bytes <= 0) return "0 B";
    const units = ["B", "KB", "MB", "GB"];
    let idx = 0;
    let val = bytes;
    while (val >= 1024 && idx < units.length - 1) {
      val /= 1024;
      idx++;
    }
    return `${val.toFixed(idx === 0 ? 0 : val >= 100 ? 0 : 1)} ${units[idx]}`;
  }

  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function showToast(msg, type = "") {
    const container = $("toastContainer");
    const el = document.createElement("div");
    el.className = `toast ${type}`;
    el.textContent = msg;
    container.appendChild(el);
    setTimeout(() => el.remove(), 4200);
  }

  function deepClone(obj) {
    return JSON.parse(JSON.stringify(obj));
  }

  function getActiveFile() {
    return state.files.find((f) => f.id === state.activeFileId) || null;
  }

  function getActiveSettings() {
    if (state.activeFileId && state.settingsByFile[state.activeFileId]) {
      return state.settingsByFile[state.activeFileId];
    }
    return state.defaultSettings;
  }

  // -------------------------------------------------------------------------
  // Initialization
  // -------------------------------------------------------------------------

  // Adjacent-article orphan pages detected by Smart Auto-Detect (lone bibliography tail / next-article opener)
  function getOrphanPages(f) {
    const list = (f && f.auto_analysis && f.auto_analysis.adjacent_article_pages) || [];
    return list.filter((o) => o && Number.isInteger(o.page) && o.page >= 1 && o.page <= f.page_count);
  }

  function formatMm(v) {
    const n = Number(v);
    return Number.isFinite(n) ? n.toFixed(1) : "4.0";
  }

  async function init() {
    bindEvents();
    await Promise.all([loadHealth(), loadDefaults()]);
    await loadExistingFiles();
  }

  async function loadHealth() {
    const badge = $("envBadge");
    try {
      const resp = await fetch("/api/health");
      const data = await resp.json();
      if (data.all_tools_ready && data.required_langs_ready) {
        badge.className = "env-badge ready";
        badge.textContent = `Offline Ready • ${data.cpu_count} Cores`;
      } else {
        badge.className = "env-badge warn";
        badge.textContent = "CLI tools or OCR langs incomplete";
      }
    } catch {
      badge.className = "env-badge warn";
      badge.textContent = "Backend unreachable";
    }
  }

  async function loadDefaults() {
    const resp = await fetch("/api/defaults");
    const data = await resp.json();
    state.defaultSettings = data.default_settings;
    const lim = data.ui_limits && data.ui_limits.padding_mm;
    if (lim) {
      const slider = $("ctrlPaddingMm");
      slider.min = String(lim.min);
      slider.max = String(lim.max);
      slider.step = String(lim.step);
    }
    syncControlsFromSettings();
  }

  async function loadExistingFiles() {
    try {
      const resp = await fetch("/api/files");
      const data = await resp.json();
      const files = data.files || [];
      if (files.length > 0) {
        for (const f of files) {
          if (!state.files.some((x) => x.id === f.id)) {
            state.files.push(f);
            state.settingsByFile[f.id] = createInitialSettingsForFile(f);
            state.customOverridesByFile[f.id] = false;
          }
        }
        if (!state.activeFileId) {
          setActiveFile(files[0].id);
        }
      }
      renderQueue();
      renderDiagnosisPanel();
    } catch {
      // ignore on fresh startup
    }
  }

  function createInitialSettingsForFile(fileMeta) {
    const base = deepClone(
      fileMeta && fileMeta.auto_settings ? fileMeta.auto_settings : state.defaultSettings
    );
    base.export_markdown = $("quickExportMd").checked;
    return base;
  }

  // -------------------------------------------------------------------------
  // Smart Auto-Detect Diagnosis & Advanced Manual Overrides
  // -------------------------------------------------------------------------

  function renderDiagnosisPanel() {
    const f = getActiveFile();
    const s = getActiveSettings();
    const body = $("diagnosisBody");
    const overridePill = $("overridePill");
    const resetBtn = $("resetAutoBtn");
    const reBtn = $("reanalyzeAutoBtn");

    if (!f || !f.auto_analysis) {
      $("diagnosisHeading").textContent = "Smart Auto-Detect Diagnosis";
      $("diagnosisSubheading").textContent =
        "Drop a scanned or digital PDF to inspect defects, orientation, layout, photos, TOC, and language automatically.";
      body.classList.add("hidden");
      overridePill.classList.add("hidden");
      resetBtn.classList.add("hidden");
      reBtn.classList.add("hidden");
      return;
    }

    const analysis = f.auto_analysis;
    const isOverridden = !!state.customOverridesByFile[f.id];
    const sampled = (analysis.sampled_pages || []).join(", ");

    $("diagnosisHeading").textContent = `Diagnosis: ${f.filename}`;
    $("diagnosisSubheading").textContent = analysis.born_digital
      ? `Born-digital native vector PDF detected (inspected pg ${sampled}) — rasterization & destructive re-OCR skipped.`
      : `Inspected sample pages (${sampled}) — enabled only the restoration filters needed for this document.`;

    overridePill.classList.toggle("hidden", !isOverridden);
    resetBtn.classList.toggle("hidden", !isOverridden);
    reBtn.classList.remove("hidden");

    const badges = analysis.summary_badges || [];
    $("summaryBadgesRow").innerHTML = badges
      .map((b, idx) => {
        const cls = analysis.born_digital && idx === 0
          ? "summary-badge born-digital"
          : idx === 0
            ? "summary-badge"
            : "summary-badge secondary";
        return `<span class="${cls}">${escapeHtml(b)}</span>`;
      })
      .join("");

    const reasons = analysis.reasons || [];
    $("diagnosisReasonsRow").innerHTML = reasons
      .map((r) => `<span class="reason-chip">${escapeHtml(r)}</span>`)
      .join("");

    body.classList.remove("hidden");
  }

  async function resetActiveToAutoDetect(refreshFromServer = false) {
    const f = getActiveFile();
    if (!f) return;

    if (refreshFromServer || !f.auto_settings) {
      showToast(`Diagnosing ${f.filename}…`);
      try {
        const resp = await fetch(`/api/files/${f.id}/auto-detect?refresh=true`, { method: "POST" });
        if (!resp.ok) throw new Error("Auto-diagnosis failed");
        const data = await resp.json();
        f.auto_settings = data.settings;
        f.auto_analysis = data.analysis;
      } catch (err) {
        showToast(err.message, "error");
        return;
      }
    }

    const fresh = deepClone(f.auto_settings);
    fresh.export_markdown = $("quickExportMd").checked;
    state.settingsByFile[f.id] = fresh;
    state.customOverridesByFile[f.id] = false;

    syncControlsFromSettings();
    renderDiagnosisPanel();
    renderThumbnails();
    renderQueue();
    showToast(`Restored Smart Auto-Detect settings for ${f.filename}`, "success");
  }

  function syncControlsFromSettings() {
    const s = getActiveSettings();
    if (!s) return;

    $("quickExportMd").checked = !!s.export_markdown;

    $("ctrlBornDigital").checked = !!s.born_digital_passthrough;
    $("ctrlRemoveDbCover").checked = !!s.remove_database_cover;
    $("ctrlRemoveOrphans").checked = s.remove_adjacent_orphan_pages !== false;
    $("ctrlFixOrientation").checked = !!s.fix_orientation;
    $("ctrlSplit2up").checked = !!s.split_2up;
    $("ctrlPreserveCover").checked = !!s.preserve_cover;
    $("ctrlKeepPage1Color").checked = !!s.keep_page1_color;
    $("ctrlNormalizeGeometry").checked = !!s.normalize_geometry;
    $("ctrlMarginNoteSafe").checked = !!s.margin_note_safe;
    $("ctrlPaddingMm").value = s.padding_mm;
    $("valPaddingMm").textContent = formatMm(s.padding_mm);
    $("ctrlMarginStyle").value = s.margin_style || "book";
    $("customMarginRow").classList.toggle("hidden", $("ctrlMarginStyle").value !== "custom");

    $("ctrlDpi").value = String(s.dpi);
    $("ctrlDeskew").value = String(s.deskew_max_angle);
    $("valDeskew").textContent = `±${s.deskew_max_angle}°`;
    $("ctrlBgNorm").value = s.background_norm_strength;
    $("ctrlRemoveEdgeStripes").checked = !!s.remove_edge_stripes;
    $("ctrlRemoveHighlighter").checked = !!s.remove_highlighter;
    $("ctrlSuppressBleed").checked = !!s.suppress_bleed_and_marks;
    $("ctrlRecoverFaded").checked = !!s.recover_faded_ink;
    $("ctrlDewarpSpine").checked = !!s.dewarp_spine_curvature;
    $("ctrlGentleDespeckle").checked = !!s.gentle_despeckle;

    $("ctrlQualityMode").value = s.quality_mode || "print_ready";
    $("ctrlAutoSecondaryLang").checked = s.auto_secondary_language !== false;
    $("ctrlThreshold").value = String(s.threshold);
    $("valThreshold").textContent = String(s.threshold);
    $("ctrlBlankMode").value = s.blank_page_mode;
    $("ctrlLinearize").checked = !!s.linearize_pdf;

    const langs = new Set(s.ocr_languages || ["tur", "eng"]);
    document.querySelectorAll(".ctrl-lang").forEach((cb) => {
      cb.checked = langs.has(cb.value);
    });

    $("ctrlAutoPageLabels").checked = s.auto_page_labels !== false;
    $("ctrlAutoToc").checked = s.auto_toc !== false;

    renderNavDrawerContent();
    updateNavBadge();
  }

  // Digitisation splash pages (JSTOR, ProQuest, Google Books, Internet Archive ...) found by the analysis
  function splashPagesOf(f) {
    const a = (f && f.auto_analysis) || {};
    if (Array.isArray(a.splash_pages) && a.splash_pages.length) return a.splash_pages;
    return a.database_cover && a.database_cover.detected ? [1] : [];
  }

  function readControlsIntoSettings(markManualOverride = false) {
    const s = getActiveSettings();
    if (!s) return;

    s.export_markdown = $("quickExportMd").checked;

    s.born_digital_passthrough = $("ctrlBornDigital").checked;
    const prevRemoveCover = s.remove_database_cover;
    s.remove_database_cover = $("ctrlRemoveDbCover").checked;

    // Sync page 1 exclusion when user toggles Auto-Remove Database Cover on a detected cover
    const f = getActiveFile();
    if (
      f &&
      f.auto_analysis &&
      f.auto_analysis.database_cover &&
      splashPagesOf(f).length &&
      prevRemoveCover !== s.remove_database_cover
    ) {
      const excl = new Set(s.excluded_pages || []);
      for (const sp of splashPagesOf(f)) {
        if (s.remove_database_cover) excl.add(sp);
        else excl.delete(sp);
      }
      s.excluded_pages = Array.from(excl).sort((a, b) => a - b);
      renderThumbnails();
    }

    // Master toggle for adjacent-article orphan pages: exclude / restore all detected orphans at once
    const prevRemoveOrphans = s.remove_adjacent_orphan_pages !== false;
    s.remove_adjacent_orphan_pages = $("ctrlRemoveOrphans").checked;
    const orphans = getOrphanPages(f);
    if (orphans.length && prevRemoveOrphans !== s.remove_adjacent_orphan_pages) {
      const excl = new Set(s.excluded_pages || []);
      for (const o of orphans) {
        if (s.remove_adjacent_orphan_pages) excl.add(o.page);
        else excl.delete(o.page);
      }
      s.excluded_pages = Array.from(excl).sort((a, b) => a - b);
      renderThumbnails();
    }

    s.fix_orientation = $("ctrlFixOrientation").checked;
    s.split_2up = $("ctrlSplit2up").checked;
    s.preserve_cover = $("ctrlPreserveCover").checked;
    s.keep_page1_color = $("ctrlKeepPage1Color").checked;
    s.normalize_geometry = $("ctrlNormalizeGeometry").checked;
    s.margin_note_safe = $("ctrlMarginNoteSafe").checked;
    const marginSlider = $("ctrlPaddingMm");
    s.padding_mm = Math.min(Number(marginSlider.max) || 25, Math.max(Number(marginSlider.min) || 2, Number(marginSlider.value) || 6));
    $("valPaddingMm").textContent = formatMm(s.padding_mm);
    s.margin_style = $("ctrlMarginStyle").value;
    $("customMarginRow").classList.toggle("hidden", s.margin_style !== "custom");

    s.dpi = Number($("ctrlDpi").value);
    s.deskew_max_angle = Number($("ctrlDeskew").value);
    $("valDeskew").textContent = `±${s.deskew_max_angle}°`;
    s.background_norm_strength = $("ctrlBgNorm").value;
    s.remove_edge_stripes = $("ctrlRemoveEdgeStripes").checked;
    s.remove_highlighter = $("ctrlRemoveHighlighter").checked;
    s.suppress_bleed_and_marks = $("ctrlSuppressBleed").checked;
    s.recover_faded_ink = $("ctrlRecoverFaded").checked;
    s.dewarp_spine_curvature = $("ctrlDewarpSpine").checked;
    s.gentle_despeckle = $("ctrlGentleDespeckle").checked;

    s.quality_mode = $("ctrlQualityMode").value;
    const prevAutoSecondary = s.auto_secondary_language !== false;
    s.auto_secondary_language = $("ctrlAutoSecondaryLang").checked;
    if (prevAutoSecondary !== s.auto_secondary_language) {
      // Switching the option re-applies the analysis result: primary language only, or primary + secondaries
      const detected = (f && f.auto_analysis && f.auto_analysis.detected_languages) || [];
      if (detected.length) {
        const wanted = new Set(s.auto_secondary_language ? detected : detected.slice(0, 1));
        document.querySelectorAll(".ctrl-lang").forEach((cb) => {
          cb.checked = wanted.has(cb.value);
        });
      }
    }
    s.threshold = Number($("ctrlThreshold").value);
    $("valThreshold").textContent = String(s.threshold);
    s.blank_page_mode = $("ctrlBlankMode").value;
    s.linearize_pdf = $("ctrlLinearize").checked;

    const selectedLangs = Array.from(document.querySelectorAll(".ctrl-lang"))
      .filter((cb) => cb.checked)
      .map((cb) => cb.value);
    s.ocr_languages = selectedLangs.length > 0 ? selectedLangs : ["tur", "eng"];

    s.auto_page_labels = $("ctrlAutoPageLabels").checked;
    s.auto_toc = $("ctrlAutoToc").checked;

    if (markManualOverride === true && state.activeFileId) {
      s.mode = "manual_override";
      state.customOverridesByFile[state.activeFileId] = true;
      renderDiagnosisPanel();
      renderQueue();
    }
  }

  // -------------------------------------------------------------------------
  // Upload & Batch Queue
  // -------------------------------------------------------------------------

  async function uploadFiles(fileList) {
    const pdfs = Array.from(fileList).filter((f) => f.name.toLowerCase().endsWith(".pdf"));
    if (pdfs.length === 0) {
      showToast("Please drop or select one or more PDF files.", "error");
      return;
    }

    const formData = new FormData();
    pdfs.forEach((f) => formData.append("files", f));

    showToast(`Uploading & diagnosing ${pdfs.length} PDF(s)…`);
    try {
      const resp = await fetch("/api/upload", { method: "POST", body: formData });
      if (!resp.ok) {
        const err = await resp.json().catch(() => ({}));
        throw new Error(err.detail || "Upload failed");
      }
      const data = await resp.json();
      const added = data.files || [];
      for (const f of added) {
        state.files.push(f);
        state.settingsByFile[f.id] = createInitialSettingsForFile(f);
        state.customOverridesByFile[f.id] = false;
      }
      if (added.length > 0) {
        setActiveFile(added[0].id);
      }
      renderQueue();
      showToast(`Diagnosed & queued ${added.length} PDF(s)`, "success");
    } catch (err) {
      showToast(err.message, "error");
    }
  }

  async function removeFile(fileId, evt) {
    evt.stopPropagation();
    try {
      await fetch(`/api/files/${fileId}`, { method: "DELETE" });
    } catch {
      // ignore
    }
    state.files = state.files.filter((f) => f.id !== fileId);
    delete state.settingsByFile[fileId];
    delete state.customOverridesByFile[fileId];
    if (state.activeFileId === fileId) {
      state.activeFileId = state.files.length > 0 ? state.files[0].id : null;
    }
    renderQueue();
    renderActiveFile();
  }

  function setActiveFile(fileId) {
    state.activeFileId = fileId;
    renderQueue();
    renderActiveFile();
  }

  function renderQueue() {
    const list = $("fileQueueList");
    $("queueSummary").textContent = `${state.files.length} file${state.files.length === 1 ? "" : "s"}`;
    $("batchCountNum").textContent = String(state.files.length);

    const hasFiles = state.files.length > 0;
    $("processActiveBtn").disabled = !state.activeFileId;
    $("processBatchBtn").disabled = !hasFiles;
    $("runPreviewBtn").disabled = !state.activeFileId;

    if (!hasFiles) {
      list.innerHTML = `<div class="empty-state-mini">Drop books or journal articles above to begin.</div>`;
      return;
    }

    list.innerHTML = "";
    for (const f of state.files) {
      const item = document.createElement("div");
      item.className = `queue-item ${f.id === state.activeFileId ? "active" : ""}`;
      const analysis = f.auto_analysis || {};
      const fileSettings = state.settingsByFile[f.id];

      let modeTag = "";
      if (analysis.born_digital) {
        modeTag = `<span class="tag tag-blue">Born-Digital</span>`;
      } else {
        const langs = (fileSettings ? fileSettings.ocr_languages : analysis.detected_languages || []).join("+");
        modeTag = `<span class="tag tag-teal">Auto: ${escapeHtml(langs)}</span>`;
      }

      const dbTag =
        analysis.database_cover && analysis.database_cover.detected
          ? `<span class="tag tag-purple">${escapeHtml(analysis.database_cover.provider)} Cover</span>`
          : "";

      const spreadTag = analysis.split_2up ? `<span class="tag tag-blue">2-Up</span>` : "";
      const orphanList = getOrphanPages(f);
      const orphanTag = orphanList.length
        ? `<span class="tag tag-purple">Adjacent p.${orphanList.map((o) => o.page).join(", ")}</span>`
        : "";

      item.innerHTML = `
        <div class="queue-item-top">
          <div class="queue-filename">${escapeHtml(f.filename)}</div>
          <button class="queue-remove" type="button" title="Remove from queue">✕</button>
        </div>
        <div class="queue-meta">
          <span class="tag">${f.page_count} pg</span>
          <span class="tag">${formatBytes(f.size_bytes)}</span>
          ${modeTag}
          ${spreadTag}
          ${dbTag}
          ${orphanTag}
        </div>
      `;
      item.addEventListener("click", () => setActiveFile(f.id));
      item.querySelector(".queue-remove").addEventListener("click", (e) => removeFile(f.id, e));
      list.appendChild(item);
    }
  }

  function renderActiveFile() {
    const f = getActiveFile();
    const card = $("activeDocCard");
    if (!f) {
      card.classList.add("hidden");
      $("dbCoverBanner").classList.add("hidden");
      $("thumbCountBadge").textContent = "0";
      $("thumbnailGrid").innerHTML = `<div class="empty-state">Drop one or more PDFs on the left to inspect pages, review auto-detected JSTOR/ProQuest covers, exclude unwanted pages, or mark Color/Photo plates.</div>`;
      renderDiagnosisPanel();
      syncControlsFromSettings();
      return;
    }

    const analysis = f.auto_analysis || {};
    card.classList.remove("hidden");
    $("activeDocDetails").innerHTML = `
      <div class="meta-cell"><span>Pages</span><strong>${f.page_count}</strong></div>
      <div class="meta-cell"><span>Original Size</span><strong>${formatBytes(f.size_bytes)}</strong></div>
      <div class="meta-cell"><span>Source Type</span><strong>${analysis.born_digital ? "Born-Digital" : "Scan / Copy"}</strong></div>
      <div class="meta-cell"><span>Layout</span><strong>${analysis.split_2up ? "2-Up Spread" : "Single Page"}</strong></div>
    `;

    const skipForPreview = new Set(getOrphanPages(f).map((o) => o.page));
    if (analysis.database_cover && analysis.database_cover.detected && f.page_count >= 2) skipForPreview.add(1);
    let firstNonCover = 1;
    while (skipForPreview.has(firstNonCover) && firstNonCover < f.page_count) firstNonCover++;
    if (f.page_count >= firstNonCover + 1) {
      $("previewPagesInput").value = `${firstNonCover}, ${Math.min(firstNonCover + 1, f.page_count)}`;
    } else {
      $("previewPagesInput").value = String(firstNonCover);
    }

    renderDiagnosisPanel();
    syncControlsFromSettings();
    renderThumbnails();
  }

  // -------------------------------------------------------------------------
  // Interactive Thumbnail Grid + Database Cover Auto-Badge
  // -------------------------------------------------------------------------

  function renderThumbnails() {
    const f = getActiveFile();
    const grid = $("thumbnailGrid");
    const dbBanner = $("dbCoverBanner");
    if (!f) return;

    const s = getActiveSettings();
    const excludedSet = new Set(s.excluded_pages || []);
    const photoSet = new Set(s.photo_pages || []);
    const dbCover = (f.auto_analysis && f.auto_analysis.database_cover) || { detected: false };

    $("thumbCountBadge").textContent = String(f.page_count);
    updateThumbSelectionStats();

    const splashPages = splashPagesOf(f);
    const splashSet = new Set(splashPages);
    if (splashPages.length && f.page_count >= 2) {
      const providers = Array.from(new Set(Object.values(dbCover.providers || {}).concat(dbCover.provider ? [dbCover.provider] : [])));
      const allExcluded = splashPages.every((p) => excludedSet.has(p));
      dbBanner.classList.remove("hidden");
      dbBanner.innerHTML = `
        <span>${escapeHtml(providers.join(" / ") || "Digitisation")} splash page${splashPages.length > 1 ? "s" : ""} detected (p. ${splashPages.join(", ")}) — ${allExcluded ? "dropped from cleaned PDF" : "currently kept in PDF"}.</span>
        <button type="button" id="toggleDbCoverBtn" class="btn btn-secondary btn-sm">
          ${allExcluded ? "Keep Splash Pages" : "Drop Splash Pages"}
        </button>
      `;
      $("toggleDbCoverBtn").addEventListener("click", () => {
        const set = new Set(s.excluded_pages || []);
        if (splashPages.every((p) => set.has(p))) {
          splashPages.forEach((p) => set.delete(p));
          s.remove_database_cover = false;
        } else {
          splashPages.forEach((p) => set.add(p));
          s.remove_database_cover = true;
        }
        s.excluded_pages = Array.from(set).sort((a, b) => a - b);
        $("ctrlRemoveDbCover").checked = s.remove_database_cover;
        renderThumbnails();
      });
    } else {
      dbBanner.classList.add("hidden");
    }

    // Adjacent-Article orphan banner with one-click restore per page
    const orphanBanner = $("orphanBanner");
    const orphans = getOrphanPages(f);
    const orphanByPage = new Map(orphans.map((o) => [o.page, o]));
    const setOrphanExcluded = (page, exclude) => {
      const set = new Set(s.excluded_pages || []);
      if (exclude) set.add(page);
      else set.delete(page);
      s.excluded_pages = Array.from(set).sort((a, b) => a - b);
      // Master toggle reflects whether any detected orphan is still excluded
      s.remove_adjacent_orphan_pages = orphans.some((o) => set.has(o.page));
      $("ctrlRemoveOrphans").checked = s.remove_adjacent_orphan_pages;
    };
    if (orphans.length) {
      orphanBanner.classList.remove("hidden");
      const parts = orphans
        .map((o) => {
          const ex = excludedSet.has(o.page);
          return `p.${o.page} (${o.position === "trailing" ? "next article" : "previous article"}) — ${ex ? "auto-excluded" : "kept"}`;
        })
        .join("; ");
      const buttons = orphans
        .map((o) => {
          const ex = excludedSet.has(o.page);
          return `<button type="button" class="btn btn-secondary btn-sm orphan-toggle" data-page="${o.page}">${ex ? "Restore" : "Exclude"} p.${o.page}</button>`;
        })
        .join("");
      orphanBanner.innerHTML = `
        <span title="${escapeHtml(orphans.map((o) => `p.${o.page}: ${o.reason}`).join("\n"))}">Adjacent-article page detected: ${escapeHtml(parts)}.</span>
        <div class="orphan-actions">${buttons}</div>
      `;
      orphanBanner.querySelectorAll(".orphan-toggle").forEach((btn) => {
        btn.addEventListener("click", () => {
          const page = Number(btn.dataset.page);
          setOrphanExcluded(page, !excludedSet.has(page));
          renderThumbnails();
        });
      });
    } else {
      orphanBanner.classList.add("hidden");
      orphanBanner.innerHTML = "";
    }

    grid.innerHTML = "";
    const frag = document.createDocumentFragment();

    for (let p = 1; p <= f.page_count; p++) {
      const isExcluded = excludedSet.has(p);
      const isPhoto = photoSet.has(p);
      const isDbCoverPage = splashSet.has(p);
      const orphanInfo = orphanByPage.get(p);

      const card = document.createElement("div");
      card.className = [
        "thumb-card",
        isExcluded ? "excluded" : "",
        isPhoto ? "photo-marked" : "",
        isDbCoverPage ? "db-cover-card" : "",
        orphanInfo ? "adjacent-card" : "",
      ]
        .filter(Boolean)
        .join(" ");

      card.innerHTML = `
        <div class="thumb-img-wrap" title="Click to toggle Exclude / Include">
          <img src="/api/files/${f.id}/thumbnail/${p}" loading="lazy" alt="Page ${p}">
          ${isExcluded ? `<span class="thumb-status-pill excluded-pill">Excluded</span>` : ""}
          ${isDbCoverPage ? `<span class="thumb-status-pill db-cover-pill">Splash Page</span>` : ""}
          ${orphanInfo ? `<span class="thumb-status-pill adjacent-pill" title="${escapeHtml(orphanInfo.reason)}">Adjacent Article</span>` : ""}
          ${isPhoto ? `<span class="thumb-status-pill photo-pill">Color/Photo</span>` : ""}
        </div>
        <div class="thumb-footer">
          <span class="thumb-page-num">p. ${p}</span>
          <div class="thumb-actions">
            <button type="button" class="thumb-mini-btn btn-photo ${isPhoto ? "active-photo" : ""}" title="Force Color/Photo preservation">Photo</button>
            <button type="button" class="thumb-mini-btn btn-excl ${isExcluded ? "active-exclude" : ""}" title="Exclude page">${isExcluded ? "Keep" : "Excl"}</button>
          </div>
        </div>
      `;

      const toggleExclude = () => {
        if (orphanInfo) {
          setOrphanExcluded(p, !excludedSet.has(p));
          renderThumbnails();
          return;
        }
        const set = new Set(s.excluded_pages || []);
        if (set.has(p)) {
          set.delete(p);
          if (isDbCoverPage) {
            s.remove_database_cover = false;
            $("ctrlRemoveDbCover").checked = false;
          }
        } else {
          set.add(p);
          if (isDbCoverPage) {
            s.remove_database_cover = true;
            $("ctrlRemoveDbCover").checked = true;
          }
        }
        s.excluded_pages = Array.from(set).sort((a, b) => a - b);
        renderThumbnails();
      };

      const togglePhoto = (evt) => {
        evt.stopPropagation();
        const set = new Set(s.photo_pages || []);
        if (set.has(p)) set.delete(p);
        else set.add(p);
        s.photo_pages = Array.from(set).sort((a, b) => a - b);
        renderThumbnails();
      };

      card.querySelector(".thumb-img-wrap").addEventListener("click", toggleExclude);
      card.querySelector(".btn-excl").addEventListener("click", (e) => {
        e.stopPropagation();
        toggleExclude();
      });
      card.querySelector(".btn-photo").addEventListener("click", togglePhoto);

      frag.appendChild(card);
    }

    grid.appendChild(frag);
  }

  function updateThumbSelectionStats() {
    const f = getActiveFile();
    const s = getActiveSettings();
    if (!f || !s) return;
    const excl = (s.excluded_pages || []).length;
    const photos = (s.photo_pages || []).length;
    $("thumbSelectionStats").textContent = `${f.page_count - excl} kept • ${excl} excluded • ${photos} photo/color marked`;
  }

  // -------------------------------------------------------------------------
  // Live Before / After Preview with Synchronized Zoom & Pan
  // -------------------------------------------------------------------------

  async function runPreview() {
    const f = getActiveFile();
    if (!f) return;

    readControlsIntoSettings(false);
    const raw = $("previewPagesInput").value;
    const pages = raw
      .split(/[,\s]+/)
      .map((x) => parseInt(x.trim(), 10))
      .filter((n) => Number.isInteger(n) && n >= 1 && n <= f.page_count)
      .slice(0, 3);

    if (pages.length === 0) {
      pages.push(1);
      $("previewPagesInput").value = "1";
    }

    const btn = $("runPreviewBtn");
    btn.disabled = true;
    btn.textContent = "Restoring & OCR…";
    $("previewContainer").innerHTML = `<div class="empty-state">Running conditional restoration &amp; live OCR on page(s) ${pages.join(", ")}…</div>`;
    $("previewStatusBanner").classList.add("hidden");
    $("previewZoomControls").classList.add("hidden");

    try {
      const resp = await fetch(`/api/files/${f.id}/preview`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ pages, settings: getActiveSettings() }),
      });
      if (!resp.ok) {
        const err = await resp.json().catch(() => ({}));
        throw new Error(err.detail || "Preview failed");
      }
      const data = await resp.json();
      renderPreviewResult(data);
    } catch (err) {
      $("previewContainer").innerHTML = `<div class="empty-state">Preview error: ${escapeHtml(err.message)}</div>`;
      showToast(err.message, "error");
    } finally {
      btn.disabled = false;
      btn.textContent = "Test Preview";
    }
  }

  function renderPreviewResult(data) {
    state.previewZoom = 1.0;
    state.previewPan = { x: 0, y: 0 };

    const estRatio =
      data.original_size_bytes > 0
        ? Math.round((1 - data.estimated_size_bytes / data.original_size_bytes) * 100)
        : 0;

    const banner = $("previewStatusBanner");
    banner.classList.remove("hidden");
    banner.innerHTML = `
      <div><strong>Estimated Final PDF:</strong> ${formatBytes(data.estimated_size_bytes)}
        <span class="muted-text">(Original: ${formatBytes(data.original_size_bytes)}, ~${estRatio >= 0 ? estRatio + "% smaller" : Math.abs(estRatio) + "% larger"})</span>
      </div>
      <div><strong>Est. Output Pages:</strong> ${data.estimated_output_pages}</div>
    `;

    $("previewZoomControls").classList.remove("hidden");
    $("zoomLevelLabel").textContent = "100%";

    const container = $("previewContainer");
    container.innerHTML = "";

    for (const item of data.items || []) {
      const card = document.createElement("div");
      card.className = "preview-item-card";

      const KIND_LABELS = {
        vector: "Native Vector",
        bilevel: "1-Bit Lossless",
        text_gray: "Print-Ready Grayscale",
        graphic_gray: "Figure / Notation (Grayscale)",
        photo_gray: "Photo (Grayscale)",
        color: "Color Preserved",
      };
      const kindLabel = KIND_LABELS[item.render_kind] || "Blank (Pure White)";

      const ocrText =
        item.ocr_snippet ||
        (item.is_blank ? "(Blank page — 0 characters OCR'd)" : "(No text detected on this page)");

      card.innerHTML = `
        <div class="preview-item-head">
          <strong>Source Page ${item.source_page} — ${escapeHtml(item.side_label)}</strong>
          <div>
            <span class="tag tag-blue">${kindLabel}</span>
            <span class="tag">Deskew: ${item.skew_angle > 0 ? "+" : ""}${item.skew_angle}°</span>
          </div>
        </div>
        <div class="preview-compare">
          <div class="preview-pane">
            <div class="preview-pane-label">Before (Original)</div>
            <div class="pan-viewport"><img src="${item.before_url}" alt="Before page ${item.source_page}"></div>
          </div>
          <div class="preview-pane">
            <div class="preview-pane-label">After (Restored &amp; Normalized)</div>
            <div class="pan-viewport"><img src="${item.after_url}" alt="After page ${item.source_page}"></div>
          </div>
        </div>
        <div class="ocr-snippet-box">
          <div class="ocr-snippet-head">
            <span>Extracted / OCR Text Snippet</span>
            <button type="button" class="btn-link copy-ocr-btn">Copy Text</button>
          </div>
          <pre class="ocr-snippet-text">${escapeHtml(ocrText)}</pre>
        </div>
      `;

      card.querySelector(".copy-ocr-btn").addEventListener("click", () => {
        navigator.clipboard.writeText(ocrText).then(() => showToast("Text snippet copied"));
      });

      container.appendChild(card);
    }

    attachPanHandlers();
    applyZoomPan();
  }

  function applyZoomPan() {
    $("zoomLevelLabel").textContent = `${Math.round(state.previewZoom * 100)}%`;
    document.querySelectorAll(".pan-viewport img").forEach((img) => {
      img.style.transform = `translate(${state.previewPan.x}px, ${state.previewPan.y}px) scale(${state.previewZoom})`;
    });
  }

  function attachPanHandlers() {
    let dragging = false;
    let startX = 0;
    let startY = 0;

    document.querySelectorAll(".pan-viewport").forEach((vp) => {
      vp.addEventListener("mousedown", (e) => {
        dragging = true;
        startX = e.clientX - state.previewPan.x;
        startY = e.clientY - state.previewPan.y;
        vp.classList.add("dragging");
      });
    });

    window.addEventListener("mousemove", (e) => {
      if (!dragging) return;
      state.previewPan.x = e.clientX - startX;
      state.previewPan.y = e.clientY - startY;
      applyZoomPan();
    });

    window.addEventListener("mouseup", () => {
      if (!dragging) return;
      dragging = false;
      document.querySelectorAll(".pan-viewport.dragging").forEach((vp) => vp.classList.remove("dragging"));
    });
  }

  // -------------------------------------------------------------------------
  // Bookmarks & Page Labels Drawer (Auto-Populated & Editable)
  // -------------------------------------------------------------------------

  function openNavDrawer() {
    renderNavDrawerContent();
    $("navDrawerBackdrop").classList.remove("hidden");
    $("navDrawer").classList.remove("hidden");
  }

  function closeNavDrawer() {
    saveNavDrawerToSettings();
    $("navDrawerBackdrop").classList.add("hidden");
    $("navDrawer").classList.add("hidden");
    updateNavBadge();
  }

  function renderNavDrawerContent() {
    const s = getActiveSettings();
    if (!s) return;

    $("ctrlAutoPageLabels").checked = s.auto_page_labels !== false;
    $("ctrlAutoToc").checked = s.auto_toc !== false;
    $("bookmarksTextarea").value = s.bookmarks_text || "";
    const activeF = getActiveFile();
    if (activeF && activeF.auto_analysis && activeF.auto_analysis.preview_bookmarks_text && !s.bookmarks_text) {
      $("bookmarksTextarea").placeholder =
        "(Auto-TOC preview — mapped automatically after cover/page exclusions)\n" +
        activeF.auto_analysis.preview_bookmarks_text;
    }

    const container = $("pageLabelRulesList");
    container.innerHTML = "";
    const rules = s.page_label_rules || [];

    if (rules.length > 0) {
      const header = document.createElement("div");
      header.className = "label-rule-labels";
      header.innerHTML = `<span>Phys. Pg</span><span>Style</span><span>Prefix</span><span>Start #</span><span></span>`;
      container.appendChild(header);
    }

    rules.forEach((rule, idx) => {
      const row = document.createElement("div");
      row.className = "label-rule-row";
      row.innerHTML = `
        <input type="number" min="1" value="${rule.start_page}" class="lr-start" title="1-based physical output page">
        <select class="lr-style">
          <option value="D" ${rule.style === "D" ? "selected" : ""}>Arabic (1, 2, 3)</option>
          <option value="r" ${rule.style === "r" ? "selected" : ""}>Roman (i, ii, iii)</option>
          <option value="R" ${rule.style === "R" ? "selected" : ""}>ROMAN (I, II, III)</option>
          <option value="none" ${rule.style === "none" ? "selected" : ""}>Prefix Only</option>
        </select>
        <input type="text" value="${escapeHtml(rule.prefix || "")}" placeholder="Prefix" class="lr-prefix">
        <input type="number" min="1" value="${rule.first_pagenum || 1}" class="lr-first" title="Starting printed number">
        <button type="button" class="queue-remove lr-del" title="Remove range">✕</button>
      `;

      const sync = () => {
        rules[idx] = {
          start_page: Math.max(1, parseInt(row.querySelector(".lr-start").value, 10) || 1),
          style: row.querySelector(".lr-style").value,
          prefix: row.querySelector(".lr-prefix").value,
          first_pagenum: Math.max(1, parseInt(row.querySelector(".lr-first").value, 10) || 1),
        };
        updateNavBadge();
      };

      row.querySelectorAll("input, select").forEach((el) => el.addEventListener("change", sync));
      row.querySelector(".lr-del").addEventListener("click", () => {
        rules.splice(idx, 1);
        renderNavDrawerContent();
        updateNavBadge();
      });

      container.appendChild(row);
    });
  }

  function saveNavDrawerToSettings() {
    const s = getActiveSettings();
    if (!s) return;
    s.bookmarks_text = $("bookmarksTextarea").value;
    s.auto_page_labels = $("ctrlAutoPageLabels").checked;
    s.auto_toc = $("ctrlAutoToc").checked;
  }

  function updateNavBadge() {
    const s = getActiveSettings();
    const badge = $("navCountBadge");
    if (!s) return;
    const bmLines = (s.bookmarks_text || "")
      .split("\n")
      .filter((l) => l.trim() && !l.trim().startsWith("#") && l.includes("|")).length;
    const ruleCount = (s.page_label_rules || []).length;
    const total = bmLines + ruleCount;
    badge.textContent = total > 0 ? String(total) : "Auto";
  }

  // -------------------------------------------------------------------------
  // Processing Jobs, Auto-TOC Pre-Population, Markdown Export & Health Report
  // -------------------------------------------------------------------------

  async function startProcessing(fileIds) {
    if (!fileIds || fileIds.length === 0) return;
    readControlsIntoSettings(false);
    saveNavDrawerToSettings();

    const exportMdGlobal = $("quickExportMd").checked;
    const payload = {
      file_ids: fileIds,
      default_settings: getActiveSettings(),
      settings_by_file: {},
    };
    for (const fid of fileIds) {
      const fs = deepClone(state.settingsByFile[fid] || getActiveSettings());
      fs.export_markdown = exportMdGlobal || !!fs.export_markdown;
      payload.settings_by_file[fid] = fs;
    }

    $("processActiveBtn").disabled = true;
    $("processBatchBtn").disabled = true;
    $("progressResultsSection").classList.remove("hidden");
    $("resultsList").innerHTML = "";
    $("errorsList").classList.add("hidden");
    $("downloadZipBtn").classList.add("hidden");
    $("jobHeading").textContent =
      fileIds.length > 1 ? `Batch Restoration (${fileIds.length} PDFs)` : "Restoring & Indexing PDF";

    try {
      const resp = await fetch("/api/jobs", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (!resp.ok) {
        const err = await resp.json().catch(() => ({}));
        throw new Error(err.detail || "Could not start job");
      }
      const data = await resp.json();
      state.activeJobId = data.job_id;
      updateJobUI(data.job);
      subscribeJobProgress(data.job_id);
    } catch (err) {
      showToast(err.message, "error");
      $("processActiveBtn").disabled = !state.activeFileId;
      $("processBatchBtn").disabled = state.files.length === 0;
    }
  }

  function subscribeJobProgress(jobId) {
    if (state.eventSource) {
      state.eventSource.close();
      state.eventSource = null;
    }
    if (state.pollTimer) {
      clearInterval(state.pollTimer);
      state.pollTimer = null;
    }

    const finishHandling = (finalJob) => {
      if (state.eventSource) {
        state.eventSource.close();
        state.eventSource = null;
      }
      if (state.pollTimer) {
        clearInterval(state.pollTimer);
        state.pollTimer = null;
      }
      $("processActiveBtn").disabled = !state.activeFileId;
      $("processBatchBtn").disabled = state.files.length === 0;

      // Sync newly auto-detected Bookmarks & Page Labels back into each file's drawer!
      if (finalJob && finalJob.results) {
        for (const r of finalJob.results) {
          const fs = state.settingsByFile[r.file_id];
          if (fs) {
            if (!fs.bookmarks_text && r.bookmarks_text) {
              fs.bookmarks_text = r.bookmarks_text;
            }
            if ((!fs.page_label_rules || fs.page_label_rules.length === 0) && r.page_label_rules) {
              fs.page_label_rules = r.page_label_rules;
            }
          }
        }
        renderNavDrawerContent();
        updateNavBadge();
      }
    };

    try {
      const es = new EventSource(`/api/jobs/${jobId}/events`);
      state.eventSource = es;
      es.onmessage = (evt) => {
        const job = JSON.parse(evt.data);
        updateJobUI(job);
        if (["completed", "partial", "failed"].includes(job.status)) {
          finishHandling(job);
          showToast(job.message, job.status === "failed" ? "error" : "success");
        }
      };
      es.onerror = () => {
        es.close();
        state.eventSource = null;
        startPollingFallback(jobId, finishHandling);
      };
    } catch {
      startPollingFallback(jobId, finishHandling);
    }
  }

  function startPollingFallback(jobId, onDone) {
    state.pollTimer = setInterval(async () => {
      try {
        const resp = await fetch(`/api/jobs/${jobId}`);
        if (!resp.ok) return;
        const job = await resp.json();
        updateJobUI(job);
        if (["completed", "partial", "failed"].includes(job.status)) {
          onDone(job);
        }
      } catch {
        // retry on next tick
      }
    }, 700);
  }

  function updateJobUI(job) {
    $("progressStepBadge").textContent = job.step_label || job.status;
    $("progressMessage").textContent = job.message || "";
    $("progressElapsed").textContent = `${Number(job.elapsed_seconds || 0).toFixed(1)}s`;
    $("progressFill").style.width = `${Math.min(100, Math.max(0, job.overall_progress || 0))}%`;
    $("progressPercent").textContent = `${Math.round(job.overall_progress || 0)}%`;
    $("progressFileMeta").textContent = `File ${job.current_file_index || 1}/${job.total_files || 1}: ${job.current_filename || ""} (page ${job.current_page || 0}/${job.total_pages || 0})`;

    const resultsList = $("resultsList");
    resultsList.innerHTML = "";
    const results = job.results || [];

    for (const r of results) {
      const card = document.createElement("div");
      card.className = "result-card";

      const savedText =
        r.compression_ratio_pct >= 0
          ? `${r.compression_ratio_pct}% smaller`
          : `${Math.abs(r.compression_ratio_pct)}% larger`;

      const health = r.health_report || { overall_score: 100, low_confidence_pages: [] };
      const healthTagCls = health.overall_score >= 85 ? "tag-ok" : "tag-warn";
      const lowPages = health.low_confidence_pages || [];

      const badgesHtml = (r.summary_badges || [])
        .map((b) => `<span class="tag tag-teal">${escapeHtml(b)}</span>`)
        .join("");

      const lowHealthHtml =
        lowPages.length > 0
          ? `<div class="health-box">
               <strong>Spot-Check Suggested (${lowPages.length} page${lowPages.length === 1 ? "" : "s"}):</strong>
               ${lowPages
                 .slice(0, 6)
                 .map((lp) => `p.${escapeHtml(lp.label)} (score ${lp.score}: ${escapeHtml(lp.reason)})`)
                 .join(" • ")}
             </div>`
          : "";

      const mdBtnHtml = r.markdown_download_url
        ? `<a class="btn btn-secondary btn-sm" href="${r.markdown_download_url}" download="${escapeHtml(r.markdown_filename)}">Download .md</a>`
        : `<button type="button" class="btn btn-secondary btn-sm gen-md-btn" data-ridx="${r.result_index}">Export Clean .md</button>`;

      card.innerHTML = `
        <div class="result-card-top">
          <div>
            <div class="result-title">${escapeHtml(r.output_filename)}</div>
            <div class="result-stats">
              <span><strong>${formatBytes(r.original_size_bytes)}</strong> → <strong>${formatBytes(r.output_size_bytes)}</strong> (${savedText})</span>
              <span>• ${r.original_pages} → ${r.output_pages} pages</span>
              <span>• ${r.bookmarks_count || 0} bookmarks</span>
              <span>• <span class="tag ${healthTagCls}">OCR Health ${health.overall_score}%</span></span>
              <span>• ${r.elapsed_seconds}s</span>
            </div>
          </div>
          <div class="result-btns">
            ${mdBtnHtml}
            <a class="btn btn-primary btn-sm" href="${r.download_url}" download="${escapeHtml(r.output_filename)}">Download PDF</a>
          </div>
        </div>
        <div class="result-badges">${badgesHtml}</div>
        ${lowHealthHtml}
      `;

      const genMdBtn = card.querySelector(".gen-md-btn");
      if (genMdBtn) {
        genMdBtn.addEventListener("click", async () => {
          genMdBtn.disabled = true;
          genMdBtn.textContent = "Exporting .md…";
          try {
            const resp = await fetch(`/api/jobs/${job.job_id}/results/${r.result_index}/export-markdown`, {
              method: "POST",
            });
            if (!resp.ok) throw new Error("Markdown export failed");
            const mdData = await resp.json();
            showToast(`Exported ${mdData.markdown_filename}`, "success");
            window.location.href = mdData.markdown_download_url;
            r.markdown_download_url = mdData.markdown_download_url;
            r.markdown_filename = mdData.markdown_filename;
            updateJobUI(job);
          } catch (err) {
            showToast(err.message, "error");
            genMdBtn.disabled = false;
            genMdBtn.textContent = "Export Clean .md";
          }
        });
      }

      resultsList.appendChild(card);
    }

    if (results.length > 0 && ["completed", "partial"].includes(job.status)) {
      $("downloadZipBtn").classList.remove("hidden");
    }

    const errors = job.errors || [];
    const errBox = $("errorsList");
    if (errors.length > 0) {
      errBox.classList.remove("hidden");
      errBox.innerHTML = errors
        .map((e) => `<div><strong>${escapeHtml(e.filename)}:</strong> ${escapeHtml(e.error)}</div>`)
        .join("");
    } else {
      errBox.classList.add("hidden");
    }
  }

  async function openOutputFolder() {
    try {
      const resp = await fetch("/api/open-output-folder", { method: "POST" });
      if (!resp.ok) throw new Error("Failed to open Finder");
      showToast("Opened output/ folder in Finder");
    } catch (err) {
      showToast(err.message, "error");
    }
  }

  // -------------------------------------------------------------------------
  // Event Binding
  // -------------------------------------------------------------------------

  function bindEvents() {
    const dropZone = $("dropZone");
    const fileInput = $("fileInput");

    dropZone.addEventListener("click", () => fileInput.click());
    dropZone.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        fileInput.click();
      }
    });
    fileInput.addEventListener("change", () => {
      if (fileInput.files && fileInput.files.length > 0) {
        uploadFiles(fileInput.files);
        fileInput.value = "";
      }
    });

    dropZone.addEventListener("dragover", (e) => {
      e.preventDefault();
      dropZone.classList.add("drag-over");
    });
    dropZone.addEventListener("dragleave", () => dropZone.classList.remove("drag-over"));
    dropZone.addEventListener("drop", (e) => {
      e.preventDefault();
      dropZone.classList.remove("drag-over");
      if (e.dataTransfer && e.dataTransfer.files) {
        uploadFiles(e.dataTransfer.files);
      }
    });

    // Global window drag-drop convenience
    window.addEventListener("dragover", (e) => e.preventDefault());
    window.addEventListener("drop", (e) => {
      if (e.target.closest("#dropZone")) return;
      e.preventDefault();
      if (e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files.length > 0) {
        uploadFiles(e.dataTransfer.files);
      }
    });

    // Collapsed Advanced Manual Overrides Accordion
    $("toggleOverridesBtn").addEventListener("click", () => {
      const panel = $("advancedOverridesPanel");
      const hidden = panel.classList.toggle("hidden");
      $("toggleOverridesBtn").setAttribute("aria-expanded", String(!hidden));
      $("overridesToggleLabel").textContent = hidden
        ? "Advanced Manual Overrides ▾"
        : "Hide Manual Overrides ▴";
    });

    $("resetAutoBtn").addEventListener("click", () => resetActiveToAutoDetect(false));
    $("reanalyzeAutoBtn").addEventListener("click", () => resetActiveToAutoDetect(true));

    // Quick Markdown Toggle (applies without flagging manual restoration override)
    $("quickExportMd").addEventListener("change", () => {
      const checked = $("quickExportMd").checked;
      for (const fid of Object.keys(state.settingsByFile)) {
        state.settingsByFile[fid].export_markdown = checked;
      }
      if (state.defaultSettings) {
        state.defaultSettings.export_markdown = checked;
      }
    });

    // Advanced manual override controls
    [
      "ctrlBornDigital",
      "ctrlRemoveDbCover",
      "ctrlRemoveOrphans",
      "ctrlFixOrientation",
      "ctrlSplit2up",
      "ctrlPreserveCover",
      "ctrlKeepPage1Color",
      "ctrlNormalizeGeometry",
      "ctrlMarginNoteSafe",
      "ctrlPaddingMm",
      "ctrlDpi",
      "ctrlDeskew",
      "ctrlBgNorm",
      "ctrlRemoveEdgeStripes",
      "ctrlRemoveHighlighter",
      "ctrlSuppressBleed",
      "ctrlRecoverFaded",
      "ctrlDewarpSpine",
      "ctrlGentleDespeckle",
      "ctrlQualityMode",
      "ctrlMarginStyle",
      "ctrlAutoSecondaryLang",
      "ctrlThreshold",
      "ctrlBlankMode",
      "ctrlLinearize",
    ].forEach((id) => {
      $(id).addEventListener("input", () => readControlsIntoSettings(true));
      $(id).addEventListener("change", () => readControlsIntoSettings(true));
    });

    document.querySelectorAll(".ctrl-lang").forEach((cb) => {
      cb.addEventListener("change", () => readControlsIntoSettings(true));
    });

    $("applyAllBtn").addEventListener("click", () => {
      readControlsIntoSettings(false);
      const src = getActiveSettings();
      if (!src) return;
      for (const f of state.files) {
        if (f.id === state.activeFileId) continue;
        const target = state.settingsByFile[f.id] || {};
        const copy = deepClone(src);
        copy.excluded_pages = target.excluded_pages || [];
        copy.photo_pages = target.photo_pages || [];
        copy.bookmarks_text = target.bookmarks_text || "";
        copy.page_label_rules = target.page_label_rules || [];
        state.settingsByFile[f.id] = copy;
        state.customOverridesByFile[f.id] = true;
      }
      renderQueue();
      showToast(`Copied manual overrides to all ${state.files.length} queued PDF(s)`, "success");
    });

    // Tabs
    document.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const tab = btn.dataset.tab;
        document.querySelectorAll(".tab-btn").forEach((b) => {
          b.classList.toggle("active", b === btn);
          b.setAttribute("aria-selected", String(b === btn));
        });
        $("tabThumbnails").classList.toggle("hidden", tab !== "thumbnails");
        $("tabPreview").classList.toggle("hidden", tab !== "preview");
        $("thumbToolbar").classList.toggle("hidden", tab !== "thumbnails");
        $("previewToolbar").classList.toggle("hidden", tab !== "preview");
      });
    });

    $("clearExclusionsBtn").addEventListener("click", () => {
      const s = getActiveSettings();
      if (!s) return;
      s.excluded_pages = [];
      s.remove_database_cover = false;
      $("ctrlRemoveDbCover").checked = false;
      s.remove_adjacent_orphan_pages = false;
      $("ctrlRemoveOrphans").checked = false;
      renderThumbnails();
    });

    // Preview & Zoom
    $("runPreviewBtn").addEventListener("click", runPreview);
    $("zoomInBtn").addEventListener("click", () => {
      state.previewZoom = Math.min(4.0, +(state.previewZoom + 0.25).toFixed(2));
      applyZoomPan();
    });
    $("zoomOutBtn").addEventListener("click", () => {
      state.previewZoom = Math.max(0.5, +(state.previewZoom - 0.25).toFixed(2));
      applyZoomPan();
    });
    $("zoomFitBtn").addEventListener("click", () => {
      state.previewZoom = 1.0;
      state.previewPan = { x: 0, y: 0 };
      applyZoomPan();
    });

    // Navigation Drawer
    $("openNavDrawerBtn").addEventListener("click", openNavDrawer);
    $("closeNavDrawerBtn").addEventListener("click", closeNavDrawer);
    $("doneNavDrawerBtn").addEventListener("click", closeNavDrawer);
    $("navDrawerBackdrop").addEventListener("click", closeNavDrawer);

    $("addLabelRuleBtn").addEventListener("click", () => {
      const s = getActiveSettings();
      if (!s) return;
      s.page_label_rules = s.page_label_rules || [];
      const lastStart = s.page_label_rules.length
        ? s.page_label_rules[s.page_label_rules.length - 1].start_page + 1
        : 1;
      s.page_label_rules.push({ start_page: lastStart, style: "D", prefix: "", first_pagenum: 1 });
      renderNavDrawerContent();
      updateNavBadge();
    });

    $("tplBookLabelsBtn").addEventListener("click", () => {
      const s = getActiveSettings();
      if (!s) return;
      s.page_label_rules = [
        { start_page: 1, style: "none", prefix: "Cover", first_pagenum: 1 },
        { start_page: 2, style: "r", prefix: "", first_pagenum: 5 },
        { start_page: 12, style: "D", prefix: "", first_pagenum: 1 },
      ];
      renderNavDrawerContent();
      updateNavBadge();
    });

    $("tplJournalLabelsBtn").addEventListener("click", () => {
      const s = getActiveSettings();
      if (!s) return;
      s.page_label_rules = [{ start_page: 1, style: "D", prefix: "", first_pagenum: 245 }];
      renderNavDrawerContent();
      updateNavBadge();
    });

    $("clearLabelsBtn").addEventListener("click", () => {
      const s = getActiveSettings();
      if (!s) return;
      s.page_label_rules = [];
      s.auto_page_labels = true;
      renderNavDrawerContent();
      updateNavBadge();
    });

    $("clearBookmarksBtn").addEventListener("click", () => {
      const s = getActiveSettings();
      if (!s) return;
      $("bookmarksTextarea").value = "";
      s.bookmarks_text = "";
      s.auto_toc = true;
      $("ctrlAutoToc").checked = true;
      updateNavBadge();
    });

    $("bookmarksTextarea").addEventListener("input", () => {
      saveNavDrawerToSettings();
      updateNavBadge();
    });
    $("ctrlAutoPageLabels").addEventListener("change", saveNavDrawerToSettings);
    $("ctrlAutoToc").addEventListener("change", saveNavDrawerToSettings);

    // Process & Finder & ZIP
    $("processActiveBtn").addEventListener("click", () => {
      if (state.activeFileId) startProcessing([state.activeFileId]);
    });
    $("processBatchBtn").addEventListener("click", () => {
      startProcessing(state.files.map((f) => f.id));
    });
    $("openFinderHeaderBtn").addEventListener("click", openOutputFolder);
    $("openFinderResultsBtn").addEventListener("click", openOutputFolder);
    $("downloadZipBtn").addEventListener("click", () => {
      if (state.activeJobId) {
        window.location.href = `/api/jobs/${state.activeJobId}/zip`;
      }
    });
  }

  document.addEventListener("DOMContentLoaded", init);
})();
