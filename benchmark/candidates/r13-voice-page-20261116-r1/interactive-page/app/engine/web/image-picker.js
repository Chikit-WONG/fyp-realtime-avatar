export function createImagePicker({panel, select, preview, retry, hint, file, name, key, upload, uploadHint, onReady, onSelect}) {
  let rows = [], loaded = false, locked = false, uploading = false, request = 0;
  const storageKey = "dh.image.v1";
  const selected = () => rows.find(row => row.id === select.value);
  const remember = () => { try { localStorage.setItem(storageKey, select.value); } catch {} };
  const remembered = () => { try { return localStorage.getItem(storageKey); } catch { return null; } };
  function update() {
    select.disabled = locked || uploading || !loaded;
    retry.disabled = locked || uploading;
    for (const control of [file, name, key]) control.disabled = locked || uploading;
    upload.disabled = locked || uploading || !file.files?.length || !key.value.trim();
    onReady(loaded && Boolean(selected()), locked || uploading);
  }
  function describe() {
    const row = selected();
    hint.textContent = locked ? "本次对话使用已选形象，结束后可更换。" :
      row ? "开始对话时会准备这个形象，请稍候。" : "请选择一个形象。";
    if (!row) { preview.removeAttribute("src"); preview.hidden = true; return; }
    const url = new URL(row.preview_url, location.origin);
    if (url.origin !== location.origin || !url.pathname.startsWith("/api/images/")) {
      loaded = false; hint.textContent = "形象预览地址不可用。"; retry.hidden = false; return;
    }
    preview.src = url.href; preview.alt = row.name; preview.hidden = false;
    onSelect(row, url.href);
  }
  async function reload(preferred) {
    if (locked || uploading) return;
    const token = ++request;
    loaded = false; update(); hint.textContent = "正在加载形象…"; retry.hidden = true;
    try {
      const response = await fetch("/api/images", {cache: "no-store", signal: AbortSignal.timeout(8000)});
      if (!response.ok) throw new Error("形象列表暂时不可用，请重试。");
      const data = await response.json();
      if (token !== request) return;
      if (!Array.isArray(data.images) || !data.images.length) throw new Error("暂无可用形象，请重试。");
      rows = data.images;
      const previous = preferred || select.value || remembered();
      select.replaceChildren(...rows.map(row => new Option(row.name, row.id)));
      if (previous && rows.some(row => row.id === previous)) select.value = previous;
      else if (previous) {
        const missing = new Option("上次形象已不可用，请重新选择", "", true, true);
        missing.disabled = true; select.prepend(missing);
      } else select.value = data.default_image_id;
      loaded = true; describe();
    } catch (error) {
      if (token !== request) return;
      hint.textContent = error.message || "形象加载失败，请重试。"; retry.hidden = false;
    }
    update();
  }
  select.addEventListener("change", () => { remember(); describe(); update(); });
  retry.addEventListener("click", () => reload());
  for (const control of [file, key]) control.addEventListener("input", update);
  upload.addEventListener("click", async () => {
    if (locked || uploading || !file.files?.length || !key.value.trim()) return;
    const source = file.files[0];
    if (!source.size || source.size > 10 * 1024 * 1024 || !["image/png", "image/jpeg"].includes(source.type)) {
      uploadHint.textContent = "请选择不超过 10 MB 的 PNG 或 JPEG 图片。"; return;
    }
    uploading = true; update(); uploadHint.textContent = "正在上传…";
    const body = new FormData(); body.append("image", source); body.append("name", name.value.trim());
    const authorization = `Bearer ${key.value.trim()}`;
    key.value = ""; // Access credentials are never put in URLs or browser storage.
    let identifier;
    try {
      const response = await fetch("/api/images", {method: "POST", body, headers: {Authorization: authorization}, signal: AbortSignal.timeout(30000)});
      const data = await response.json();
      if (!response.ok) {
        const message = response.status === 401 ? "访问密钥不正确，请重新输入。" :
          response.status === 409 ? "当前无法上传，请结束对话或稍后重试。" : data.detail;
        throw new Error(typeof message === "string" ? message : "上传失败，请检查图片后重试。");
      }
      if (!data.image?.id) throw new Error("上传结果不完整，请刷新形象列表。");
      identifier = data.image.id;
      file.value = ""; name.value = "";
      uploadHint.textContent = "图片已保存，开始对话时会准备新形象。";
    } catch (error) {
      uploadHint.textContent = error.name === "TimeoutError" ? "上传超时，请先刷新形象列表查看结果。" : error.message || "上传失败，请重试。";
    } finally { uploading = false; update(); }
    if (identifier) { await reload(identifier); remember(); }
  });
  async function prepareCall() {
    const row = selected();
    if (!loaded || !row || uploading) throw new Error("请先选择一个可用形象。");
    locked = true; ++request; describe(); update();
    const response = await fetch(`/api/images/${encodeURIComponent(row.id)}/selection?revision=${encodeURIComponent(row.revision)}`, {
      cache: "no-store", signal: AbortSignal.timeout(8000)
    });
    if (!response.ok) {
      loaded = false; retry.hidden = false; update();
      throw new Error("形象暂时不可用，请刷新列表后重新选择。");
    }
    const value = await response.json();
    if (value.image_id !== row.id || value.revision !== row.revision) {
      loaded = false; retry.hidden = false; update();
      throw new Error("形象已更新，请重新选择。");
    }
    remember();
    return new URLSearchParams({image_id: row.id, image_revision: row.revision});
  }
  function release() { locked = false; describe(); update(); }
  panel.hidden = false;
  return {load: reload, prepareCall, release};
}
