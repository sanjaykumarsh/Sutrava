// Change 0033: draws every chart figure (figure[data-chart3d], from templates/_charts.html) in 3D with three.js.
// The SVG stays in the figure (visually hidden, still read by screen readers). Without WebGL, with broken data or
// with "reduce motion" turned on, nothing changes and the flat SVG shows. Labels and values reach the page only
// through textContent. There is no constant animation loop: a frame is drawn only for the grow-in, a drag, a hover
// change, a resize or a theme change.
// Change 0034: bars are coloured by metric (data-hue, a one-hue ramp by height) or by status (point.tone), from the
// --chart-* CSS variables; value labels float above the bars and category/date labels sit on the floor in front.
import * as THREE from "./three.module.js";

const SPAN = 10;            // the bar row is fitted into this many scene units, however many bars there are
const MAX_H = 4;            // height of the tallest bar
const GROW_MS = 600;
const PITCH_MIN = THREE.MathUtils.degToRad(10), PITCH_MAX = THREE.MathUtils.degToRad(60);
const charts = new Set();
const darkScheme = matchMedia("(prefers-color-scheme: dark)");

// daisyUI theme colours are oklch(...), which THREE.Color can't parse: let a 2D canvas resolve them to sRGB.
const probe = document.createElement("canvas").getContext("2d", { willReadFrequently: true });
function themeColor(name, fallback) {
  const value = getComputedStyle(document.documentElement).getPropertyValue(name).trim() || fallback;
  probe.clearRect(0, 0, 1, 1);
  probe.fillStyle = fallback;
  probe.fillStyle = value;
  probe.fillRect(0, 0, 1, 1);
  const [r, g, b] = probe.getImageData(0, 0, 1, 1).data;
  return new THREE.Color().setRGB(r / 255, g / 255, b / 255, THREE.SRGBColorSpace);
}

function formatValue(v) {
  return Number.isInteger(v) ? v.toLocaleString() : v.toLocaleString(undefined, { maximumFractionDigits: 2 });
}

class Chart3D {
  constructor(figure, points) {
    this.figure = figure;
    this.points = points;
    const canvas = document.createElement("canvas");
    canvas.setAttribute("aria-hidden", "true");
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });  // throws without WebGL
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.canvas = canvas;

    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(35, 2, 0.1, 200);
    this.yaw = THREE.MathUtils.degToRad(-20);
    this.pitch = THREE.MathUtils.degToRad(25);
    this.scene.add(new THREE.AmbientLight(0xffffff, 1.4));
    const sun = new THREE.DirectionalLight(0xffffff, 2.2);
    sun.position.set(4, 8, 6);
    this.scene.add(sun);

    const n = Math.max(points.length, 1);
    const pitchX = SPAN / n;
    this.barWidth = pitchX / 1.25;                       // the gap is 25 % of a bar's width
    this.barDepth = THREE.MathUtils.clamp(this.barWidth, 0.3, 1.2);
    const top = Math.max(...points.map((p) => p.value), 0) || 1;
    this.hue = figure.dataset.hue || null;   // daily charts; status charts colour each bar by its tone

    this.box = new THREE.BoxGeometry(1, 1, 1).translate(0, 0.5, 0);  // base at y = 0
    this.bars = points.map((p, i) => {
      const bar = new THREE.Mesh(this.box, new THREE.MeshStandardMaterial({ roughness: 0.5, metalness: 0.05 }));
      bar.position.x = -SPAN / 2 + pitchX * (i + 0.5);
      bar.userData = { point: p, share: p.value / top, height: Math.max(p.value / top, 0.002) * MAX_H,
                       base: new THREE.Color() };
      this.scene.add(bar);
      return bar;
    });
    this.labels = this.makeLabels(points, top);

    const floorDepth = this.barDepth + 1.5;
    this.floorMaterial = new THREE.MeshStandardMaterial({ transparent: true, opacity: 0.55, roughness: 1 });
    this.floor = new THREE.Mesh(new THREE.PlaneGeometry(SPAN + 1, floorDepth), this.floorMaterial);
    this.floor.rotation.x = -Math.PI / 2;
    this.floor.position.y = -0.01;
    this.scene.add(this.floor);
    this.grid = null;
    this.floorDepth = floorDepth;

    this.tip = document.createElement("div");
    this.tip.className = "chart3d-tip";
    this.tip.hidden = true;
    this.raycaster = new THREE.Raycaster();
    this.hovered = null;

    this.recolor(false);
    figure.insertBefore(canvas, figure.querySelector("svg"));
    figure.appendChild(this.labels.layer);
    figure.appendChild(this.tip);
    figure.classList.add("is-3d");
    this.bind();
    this.resizeObserver = new ResizeObserver(() => this.resize());
    this.resizeObserver.observe(figure);
    this.resize();
    this.grow();
  }

  makeLabels(points, top) {
    // HTML text projected from the scene: sharp at any angle, and only ever textContent
    const layer = document.createElement("div");
    layer.className = "chart3d-labels";
    layer.setAttribute("aria-hidden", "true");
    const n = points.length;
    const busiest = points.findIndex((p) => p.value === top);
    const values = points.map((p, i) => {
      if (n > 16 && i !== busiest && i !== n - 1) return null;   // many bars: label the busiest and the latest only
      const el = document.createElement("span");
      el.className = "val";
      el.textContent = formatValue(p.value);
      layer.appendChild(el);
      return el;
    });
    const cats = points.map((p) => {
      const el = document.createElement("span");
      el.className = "cat";
      el.textContent = p.label;
      layer.appendChild(el);
      return el;
    });
    return { layer, values, cats, step: 1 };
  }

  recolor(draw = true) {
    const text = themeColor("--color-base-content", "#1f2937");
    const page = themeColor("--color-base-100", "#ffffff");
    const hue = this.hue && themeColor(`--chart-${this.hue}`, "#2a78d6");
    const tones = {};
    for (const bar of this.bars) {
      const { point, share } = bar.userData;
      if (hue) {
        // one-hue ramp: the busiest day in full colour, quiet days paler (never fading into the floor)
        bar.userData.base.copy(hue).lerp(page, (1 - share) * 0.5);
      } else {
        const tone = point.tone || "other";
        tones[tone] ??= themeColor(`--chart-${tone}`, "#888780");
        bar.userData.base.copy(tones[tone]);
      }
      bar.material.color.copy(bar.userData.base);
    }
    if (this.hovered) this.highlight(this.hovered, true);
    this.floorMaterial.color.copy(themeColor("--color-base-300", "#e5e7eb"));
    const gridColor = page.clone().lerp(text, 0.35);
    if (this.grid) {
      this.scene.remove(this.grid);
      this.grid.geometry.dispose();
      this.grid.material.dispose();
    }
    this.grid = new THREE.GridHelper(SPAN + 1, 11, gridColor, gridColor);
    this.grid.scale.z = this.floorDepth / (SPAN + 1);
    this.scene.add(this.grid);
    if (draw) this.render();
  }

  bind() {
    let drag = null;
    const c = this.canvas;
    c.addEventListener("pointerdown", (e) => {
      drag = { x: e.clientX, y: e.clientY, moved: 0 };
      c.setPointerCapture(e.pointerId);
      c.classList.add("dragging");
      this.hover(null);
    });
    c.addEventListener("pointermove", (e) => {
      if (drag) {
        this.yaw += (e.clientX - drag.x) * 0.01;
        this.pitch = THREE.MathUtils.clamp(this.pitch + (e.clientY - drag.y) * 0.01, PITCH_MIN, PITCH_MAX);
        drag = { x: e.clientX, y: e.clientY, moved: drag.moved + Math.abs(e.clientX - drag.x) + Math.abs(e.clientY - drag.y) };
        this.render();
      } else {
        this.hover(e);
      }
    });
    const end = (e) => {
      if (!drag) return;
      const tap = e.type === "pointerup" && drag.moved < 5;
      drag = null;
      c.classList.remove("dragging");
      if (c.hasPointerCapture(e.pointerId)) c.releasePointerCapture(e.pointerId);
      if (tap) this.hover(e);  // a tap (touch has no hover) shows the bar's value
    };
    c.addEventListener("pointerup", end);
    c.addEventListener("pointercancel", end);
    c.addEventListener("pointerleave", () => { if (!drag) this.hover(null); });
  }

  hover(e) {
    let hit = null;
    if (e) {
      const r = this.canvas.getBoundingClientRect();
      const ndc = new THREE.Vector2(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
      this.raycaster.setFromCamera(ndc, this.camera);
      hit = this.raycaster.intersectObjects(this.bars, false)[0]?.object || null;
    }
    if (hit) {
      const f = this.figure.getBoundingClientRect();
      const p = hit.userData.point;
      this.tip.textContent = `${p.label}: ${formatValue(p.value)}`;
      this.tip.style.left = `${e.clientX - f.left}px`;
      this.tip.style.top = `${e.clientY - f.top}px`;
      this.tip.hidden = false;
    } else {
      this.tip.hidden = true;
    }
    if (hit === this.hovered) return;
    if (this.hovered) this.highlight(this.hovered, false);
    if (hit) this.highlight(hit, true);
    this.hovered = hit;
    this.render();
  }

  highlight(bar, on) {
    bar.material.color.copy(bar.userData.base);
    if (on) bar.material.color.lerp(new THREE.Color(0xffffff), 0.3);
  }

  placeLabels() {
    const { values, cats } = this.labels;
    const c = this.canvas.getBoundingClientRect(), f = this.figure.getBoundingClientRect();
    if (!c.width) return;
    const dx = c.left - f.left, dy = c.top - f.top;
    const n = this.bars.length;
    const v = new THREE.Vector3();
    const project = (x, y, z) => {
      v.set(x, y, z).project(this.camera);
      const inView = v.z < 1 && Math.abs(v.x) <= 1.05 && Math.abs(v.y) <= 1.05;
      return inView ? { x: dx + (v.x + 1) / 2 * c.width, y: dy + (1 - v.y) / 2 * c.height } : null;
    };
    // place one group of labels, skipping any that would overlap one already placed (the order sets priority)
    const placeGroup = (items) => {
      const taken = [];
      for (const { el, at } of items) {
        if (!el) continue;
        el.style.visibility = "hidden";
        if (!at) continue;
        el.style.left = `${at.x}px`;
        el.style.top = `${at.y}px`;
        el._w ??= el.offsetWidth + 6;     // the text never changes: measure once
        const left = at.x - el._w / 2, right = at.x + el._w / 2;
        if (taken.some((t) => left < t.right && right > t.left && Math.abs(at.y - t.y) < 12)) continue;
        taken.push({ left, right, y: at.y });
        el.style.visibility = "visible";
      }
    };
    // the latest first, then the busiest, then the rest from the left
    const order = [n - 1, ...this.bars.map((_, i) => i).filter((i) => i !== n - 1)
      .sort((a, b) => (this.bars[b].userData.share === 1) - (this.bars[a].userData.share === 1) || a - b)];
    placeGroup(order.map((i) => ({
      el: this.bars[i].userData.point.value ? values[i] : null,   // no "0" labels: hover or tap shows them
      at: project(this.bars[i].position.x, this.bars[i].scale.y + 0.15, 0),
    })));
    for (let i = 0; i < n; i++) if (values[i] && !this.bars[i].userData.point.value) values[i].style.visibility = "hidden";
    placeGroup(order.map((i) => ({ el: cats[i], at: project(this.bars[i].position.x, 0, this.barDepth / 2 + 0.35) })));
  }

  setGrowth(t) {
    for (const bar of this.bars) bar.scale.set(this.barWidth, bar.userData.height * t, this.barDepth);
  }

  grow() {
    const start = performance.now();
    const step = (now) => {
      if (this.disposed) return;
      const t = Math.min((now - start) / GROW_MS, 1);
      this.setGrowth(1 - (1 - t) ** 3);   // ease-out
      this.draw();
      if (t < 1) requestAnimationFrame(step);
    };
    this.setGrowth(0);
    requestAnimationFrame(step);
  }

  resize() {
    const w = this.canvas.clientWidth, h = this.canvas.clientHeight;
    if (!w || !h) return;
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h;
    this.render();
  }

  placeCamera() {
    // keep the whole row (and the tallest bar) in view at any width
    const vfov = THREE.MathUtils.degToRad(this.camera.fov);
    const hfov = 2 * Math.atan(Math.tan(vfov / 2) * this.camera.aspect);
    const dist = Math.max(((SPAN + 1) / 2) / Math.tan(hfov / 2), (MAX_H + 1) / Math.tan(vfov / 2)) * 1.05;
    const target = new THREE.Vector3(0, MAX_H * 0.35, 0);
    this.camera.position.set(
      target.x + dist * Math.cos(this.pitch) * Math.sin(this.yaw),
      target.y + dist * Math.sin(this.pitch),
      target.z + dist * Math.cos(this.pitch) * Math.cos(this.yaw));
    this.camera.lookAt(target);
    this.camera.updateProjectionMatrix();
  }

  draw() {
    this.placeCamera();
    this.renderer.render(this.scene, this.camera);
    this.placeLabels();
  }

  render() {  // coalesce requests into one frame
    if (this.pending || this.disposed) return;
    this.pending = true;
    requestAnimationFrame(() => { this.pending = false; if (!this.disposed) this.draw(); });
  }

  dispose() {
    this.disposed = true;
    this.resizeObserver.disconnect();
    this.box.dispose();
    this.floor.geometry.dispose();
    for (const m of [...this.bars.map((b) => b.material), this.floorMaterial, this.grid.material]) m.dispose();
    this.labels.layer.remove();
    this.grid.geometry.dispose();
    this.renderer.dispose();
    this.renderer.forceContextLoss();
    charts.delete(this);
  }
}

function upgrade(root = document) {
  for (const figure of root.querySelectorAll("figure[data-chart3d]:not(.is-3d)")) {
    let points;
    try {
      points = JSON.parse(figure.dataset.chart3d);
      if (!Array.isArray(points) || !points.length || !points.every((p) => Number.isFinite(p.value))) continue;
    } catch {
      continue;
    }
    try {
      charts.add(new Chart3D(figure, points));
    } catch {
      return;  // no WebGL: leave every SVG as it is
    }
  }
}

if (!matchMedia("(prefers-reduced-motion: reduce)").matches) {
  upgrade();
  darkScheme.addEventListener("change", () => { for (const c of charts) c.recolor(); });
  document.addEventListener("htmx:beforeSwap", (e) => {
    const target = e.detail && e.detail.target;
    if (!target) return;
    for (const c of [...charts]) if (target.contains(c.figure)) c.dispose();
  });
  document.addEventListener("htmx:afterSwap", () => upgrade());
}
