export function createVoicePicker({panel, select, preview, retry, hint, audio, onReady}) {
  let rows = [], loaded = false, locked = false, request = 0, play = 0;
  const key = "dh.voice.zh.v1";
  const selected = () => rows.find(row => row.id === select.value);
  const remember = () => { try { localStorage.setItem(key, select.value); } catch {} };
  const remembered = () => { try { return localStorage.getItem(key); } catch { return null; } };
  function update() {
    select.disabled = locked || !loaded;
    preview.disabled = locked || !loaded || !selected()?.preview_url;
    retry.disabled = locked;
    onReady(loaded && Boolean(selected()), locked);
  }
  function stopPreview() {
    ++play;
    audio.pause(); audio.removeAttribute("src"); audio.load();
    preview.textContent = "试听";
    preview.setAttribute("aria-pressed", "false");
  }
  function describe() {
    const row = selected();
    hint.textContent = locked ? "本次对话使用已选声音，结束后可更换。" :
      row ? (row.preview_url ? row.description : `${row.description} · 试听尚未准备好`) : "请选择一个声音。";
  }
  async function reload() {
    if (locked) return;
    const token = ++request;
    stopPreview(); loaded = false; update();
    hint.textContent = "正在加载声音…"; retry.hidden = true;
    try {
      const response = await fetch("/api/voices?lang=zh", {cache: "no-store", signal: AbortSignal.timeout(8000)});
      if (!response.ok) throw new Error("声音暂时无法加载，请重试。");
      const data = await response.json();
      if (token !== request) return;
      if (!Array.isArray(data.voices) || !data.voices.length) throw new Error("暂无可用声音，请重试。");
      rows = data.voices;
      const previous = select.value || remembered();
      select.replaceChildren(...rows.map(row => new Option(row.name, row.id)));
      if (previous && rows.some(row => row.id === previous)) select.value = previous;
      else if (previous) {
        const removed = new Option("上次选择的声音已不可用，请重新选择", "", true, true);
        removed.disabled = true; select.prepend(removed);
      } else select.value = data.default_voice_id;
      loaded = true; describe();
    } catch (error) {
      if (token !== request) return;
      hint.textContent = error.message || "声音加载失败，请重试。"; retry.hidden = false;
    }
    update();
  }
  select.addEventListener("change", () => { stopPreview(); remember(); describe(); update(); });
  retry.addEventListener("click", reload);
  preview.addEventListener("click", async () => {
    if (locked || !selected()?.preview_url) return;
    if (preview.getAttribute("aria-pressed") === "true") { stopPreview(); describe(); return; }
    stopPreview(); const token = play;
    const url = new URL(selected().preview_url, location.origin);
    if (url.origin !== location.origin || !url.pathname.startsWith("/api/voices/")) {
      hint.textContent = "试听地址不可用。"; return;
    }
    audio.src = url.href;
    preview.textContent = "停止试听"; preview.setAttribute("aria-pressed", "true");
    hint.textContent = selected().preview_text;
    try { await audio.play(); }
    catch {
      if (token !== play) return;
      stopPreview(); hint.textContent = "试听播放失败，请重试。";
    }
  });
  audio.addEventListener("ended", () => { stopPreview(); describe(); });
  audio.addEventListener("error", () => {
    if (audio.hasAttribute("src")) { stopPreview(); hint.textContent = "试听加载失败，请重试。"; }
  });
  async function prepareCall() {
    const row = selected();
    if (!loaded || !row) throw new Error("请先选择一个可用声音。");
    locked = true; stopPreview(); describe(); update();
    const query = new URLSearchParams({lang: "zh", voice_id: row.id, voice_revision: row.revision});
    let response;
    try {
      response = await fetch(`/api/voices/${encodeURIComponent(row.id)}/selection?lang=zh&revision=${encodeURIComponent(row.revision)}`, {
        cache: "no-store", signal: AbortSignal.timeout(8000)
      });
    } catch {
      loaded = false; retry.hidden = false; update();
      throw new Error("暂时无法确认声音，请重试。");
    }
    if (!response.ok) {
      loaded = false; retry.hidden = false; update();
      let message = "这个声音暂时不可用，请重新选择。";
      try { message = (await response.json()).detail || message; } catch {}
      throw new Error(message);
    }
    const value = await response.json();
    if (value.voice_id !== row.id || value.revision !== row.revision) {
      loaded = false; retry.hidden = false; update();
      throw new Error("声音已更新，请重新选择。");
    }
    remember();
    return query;
  }
  function release() { locked = false; stopPreview(); describe(); update(); }
  panel.hidden = false;
  return {load: reload, prepareCall, release, stopPreview};
}
