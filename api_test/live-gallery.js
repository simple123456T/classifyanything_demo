// Keep the live grid in completion order. The evaluation report uses dataset order.
class LiveGallery {
  constructor() {
    const ids = ["Gallery", "Levels", "State", "Search", "Reset", "Count", "Progress", "Grid", "Empty",
      "Prev", "Next", "Numbers", "Size", "Page", "Preview", "Picture", "File", "Info"];
    this.ui = Object.fromEntries(ids.map(id => [id, document.getElementById(`live${id}`)]));
    const ui = this.ui;
    ui.Search.addEventListener("input", () => this.filter());
    ui.State.addEventListener("change", () => {
      if (["unmatched", "failed"].includes(ui.State.value)) this.selectPath("");
      else this.filter();
    });
    ui.Reset.addEventListener("click", () => {
      ui.Search.value = "";
      ui.State.value = "all";
      this.selectPath("");
    });
    ui.Prev.addEventListener("click", () => this.go(this.page - 1));
    ui.Next.addEventListener("click", () => this.go(this.page + 1));
    ui.Size.addEventListener("change", () => this.go(1));
    ui.Page.addEventListener("change", () => this.go(ui.Page.valueAsNumber));
    ui.Page.addEventListener("keydown", event => {
      if (event.key === "Enter") ui.Page.blur();
    });
    ui.Preview.addEventListener("close", () => this.release(ui.Picture));
  }

  clear() {
    cancelAnimationFrame(this.frame);
    this.frame = null;
    this.ui.Preview.close();
    this.ui.Levels.replaceChildren();
    this.release(this.ui.Grid);
    this.ui.Gallery.classList.add("hidden");
    this.run = null;
    this.images = [];
    this.completed = [];
    this.visible = [];
    this.counts = new Map();
    this.children = new Map();
    this.counters = new Map();
    this.page = 1;
    this.pageKey = "";
  }

  start(run, images) {
    this.clear();
    this.run = run;
    this.images = images;
    for (const path of run.labels) {
      let parent = "";
      for (const name of path.split(" / ")) {
        const full = parent ? `${parent} / ${name}` : name;
        if (!this.children.has(parent)) this.children.set(parent, new Map());
        this.children.get(parent).set(full, name);
        this.counts.set(full, 0);
        parent = full;
      }
    }
    this.ui.State.value = "all";
    this.ui.Search.value = "";
    this.ui.Gallery.classList.remove("hidden");
    this.selectPath("");
  }

  selectPath(path) {
    this.path = path;
    if (path && this.ui.State.value !== "matched") this.ui.State.value = "all";
    this.ui.Levels.replaceChildren();
    this.counters.clear();
    const parts = path ? path.split(" / ") : [];
    let parent = "";
    const levels = ["一", "二", "三", "四", "五", "六", "七", "八", "九", "十"];
    for (let depth = 0; this.children.has(parent); depth++) {
      const row = document.createElement("div");
      row.className = "live-row";
      const heading = document.createElement("span");
      heading.className = "live-row-name";
      heading.textContent = `${levels[depth] ?? depth + 1}级分类`;
      const buttons = document.createElement("div");
      buttons.className = "live-categories";
      const selected = parts.slice(0, depth + 1).join(" / ");
      for (const [key, name] of [[parent, "全部"], ...this.children.get(parent)]) {
        const button = document.createElement("button");
        button.type = "button";
        button.setAttribute("aria-pressed", String(selected === key));
        button.textContent = name;
        if (key !== parent) {
          const count = document.createElement("span");
          this.counters.set(key, count);
          button.append(count);
        }
        button.addEventListener("click", () => this.selectPath(key));
        buttons.append(button);
      }
      row.append(heading, buttons);
      this.ui.Levels.append(row);
      if (depth >= parts.length) break;
      parent = selected;
    }
    this.filter();
  }

  accepts(entry) {
    if (this.path && !entry.categories.has(this.path)) return false;
    const state = this.ui.State.value;
    if (state !== "all" && state !== entry.state) return false;
    return !this.search || entry.record.path.toLowerCase().includes(this.search);
  }

  filter() {
    this.search = this.ui.Search.value.trim().toLowerCase();
    this.visible = this.completed.filter(entry => this.accepts(entry));
    this.go(1);
  }

  add(index, record) {
    const categories = new Set(record.matches?.keys());
    for (const parent of record.parents ?? []) categories.add(parent);
    for (const path of categories) this.counts.set(path, (this.counts.get(path) ?? 0) + 1);
    const entry = { index, record, categories, state: categories.size ? "matched" : record.state };
    this.completed.push(entry);
    if (this.accepts(entry)) this.visible.push(entry);
    // Rendering and image decoding never block the next inference request.
    if (this.frame == null) this.frame = requestAnimationFrame(() => this.render());
  }

  get pageCount() {
    return Math.max(1, Math.ceil(this.visible.length / Number(this.ui.Size.value)));
  }

  go(page) {
    if (Number.isInteger(page)) this.page = Math.max(1, Math.min(page, this.pageCount));
    this.ui.Page.value = String(this.page);
    this.release(this.ui.Grid);
    this.render();
  }

  render() {
    cancelAnimationFrame(this.frame);
    this.frame = null;
    const ui = this.ui;
    const total = this.visible.length;
    const size = Number(ui.Size.value);
    const pages = this.pageCount;
    const stats = this.run.stats;
    ui.Count.textContent = `共 ${total} 张`;
    ui.Progress.textContent = `${this.run.device === "cpu" ? "CPU" : "GPU"} · ${this.run.state} · 已处理 ${stats.processed} / ${this.images.length} · 未命中 ${stats.unmatched} · 失败 ${stats.failed}`;
    for (const [key, node] of this.counters) {
      const text = `(${this.counts.get(key)})`;
      if (node.textContent !== text) node.textContent = text;
    }
    ui.Empty.hidden = total > 0;
    ui.Empty.textContent = this.completed.length ? "当前筛选条件下暂无图片" : this.run.endedAt ? "暂无图片" : "等待第一张图片完成分类…";
    const offset = (this.page - 1) * size;
    const end = Math.min(total, offset + size);
    for (let i = offset + ui.Grid.childElementCount; i < end; i++) {
      ui.Grid.append(this.tile(this.visible[i]));
    }
    const key = `${this.page}-${pages}`;
    if (key === this.pageKey) return;
    this.pageKey = key;
    ui.Prev.disabled = this.page === 1;
    ui.Next.disabled = this.page === pages;
    ui.Page.max = String(pages);
    ui.Numbers.replaceChildren();
    const start = Math.max(1, Math.min(this.page - 2, pages - 4));
    for (let i = start; i <= Math.min(pages, start + 4); i++) {
      const button = document.createElement("button");
      button.type = "button";
      button.textContent = String(i);
      button.className = "btn btn-outline btn-sm";
      if (i === this.page) button.setAttribute("aria-current", "page");
      button.addEventListener("click", () => this.go(i));
      ui.Numbers.append(button);
    }
  }

  release(container) {
    for (const img of container.querySelectorAll("img")) {
      if (img.src.startsWith("blob:")) URL.revokeObjectURL(img.src);
    }
    container.replaceChildren();
  }

  picture(index, preview = false) {
    const image = this.images[index];
    const img = new Image();
    img.alt = image.path.split(/[\\/]/).pop();
    img.loading = preview ? "eager" : "lazy";
    img.decoding = "async";
    img.referrerPolicy = "no-referrer";
    img.addEventListener("error", () => {
      if (img.src.startsWith("blob:")) URL.revokeObjectURL(img.src);
      const message = document.createElement("span");
      message.className = "live-missing";
      message.textContent = `无法预览 · ${img.alt}`;
      img.replaceWith(message);
    });
    img.src = image.url ?? URL.createObjectURL(image.file);
    return img;
  }

  tile(entry) {
    const { index, record, state } = entry;
    const button = document.createElement("button");
    button.type = "button";
    button.className = "live-tile";
    const ratio = Math.max(0.55, Math.min(2.2, record.aspectRatio ?? 1));
    button.style.setProperty("--tile-ratio", String(ratio));
    const caption = document.createElement("span");
    caption.className = "live-caption";
    if (state === "failed") caption.textContent = "请求失败";
    else if (state === "unmatched") caption.textContent = "未命中";
    else {
      const first = record.matches.has(this.path) ? this.path : record.matches.keys().next().value;
      caption.textContent = first + (record.matches.size > 1 ? ` +${record.matches.size - 1}` : "");
    }
    button.title = `${record.path}\n${record.error ?? [...(record.matches?.keys() ?? [])].join("\n")}`;
    button.append(this.picture(index), caption);
    button.addEventListener("click", () => this.preview(entry));
    return button;
  }

  preview({ index, record }) {
    const ui = this.ui;
    ui.File.textContent = record.path.split(/[\\/]/).pop();
    this.release(ui.Picture);
    ui.Picture.append(this.picture(index, true));
    ui.Info.replaceChildren();
    const note = document.createElement("p");
    note.textContent = record.error ?? (record.matches?.size ? `命中 ${record.matches.size} 个类别` : "未命中");
    ui.Info.append(note);
    for (const [path, score] of record.matches ?? []) {
      const row = document.createElement("div");
      row.className = "eval-prediction";
      const value = document.createElement("small");
      value.textContent = score ?? "子类归入";
      row.append(path, value);
      ui.Info.append(row);
    }
    const path = document.createElement("p");
    path.className = "card-note";
    path.textContent = record.path;
    ui.Info.append(path);
    ui.Preview.showModal();
  }
}
