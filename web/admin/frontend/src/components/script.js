/* 會動的部分：Sinco 角色與功能方塊的光。
   畫面內容與邏輯都在 action.py；這裡只處理每秒要重畫很多次的動畫，交給 PyScript 會太慢，
   而且載入 Python 的那幾秒角色也要能動。造型與參數對齊電腦版 desktop/Controls/Orb.cs、GlowTile.cs。 */
(() => {
  const root = document.documentElement;

  // 減少動態效果：使用者在設定選過就照選的，否則跟著系統設定。
  let saved = null;
  try { saved = localStorage.getItem("sinco-calm"); } catch { /* 瀏覽器禁止儲存時用系統設定 */ }
  root.classList.toggle("calm", saved ? saved === "1" : matchMedia("(prefers-reduced-motion: reduce)").matches);
  const calm = () => root.classList.contains("calm");

  const MAIN = [132, 201, 242], PARTNER = [159, 221, 180], GRAY = [91, 107, 100], BG = [13, 20, 18], WHITE = [255, 255, 255];
  const EYE = "#0c1713";
  const FRAME_MS = 1000 / 30; // 每秒 30 格就夠順，訓練模型時才不會跟著搶 CPU
  const mix = (a, b, t) => a.map((v, i) => v + (b[i] - v) * t);
  const rgba = (c, alpha = 1) => `rgba(${c.map(Math.round).join(",")},${alpha})`;

  let pointer = null;
  addEventListener("pointermove", event => { pointer = [event.clientX, event.clientY]; }, { passive: true });

  /** <sinco-orb mood="idle|thinking|asleep">：會呼吸、眨眼，眼睛跟著滑鼠看。 */
  class SincoOrb extends HTMLElement {
    static observedAttributes = ["mood"];

    connectedCallback() {
      if (!this.canvas) {
        this.canvas = document.createElement("canvas");
        this.append(this.canvas);
        this.setAttribute("aria-hidden", "true");
        this.time = Math.random() * 4;
        this.energy = 0;
        this.awake = this.mood === "asleep" ? 0 : 1;
        this.look = [0, 0];
      }
      // 看不到的時候（別的頁面、捲出畫面）停止重畫
      this.observer = new IntersectionObserver(entries => {
        this.visible = entries[entries.length - 1].isIntersecting;
        this.queue();
      });
      this.observer.observe(this);
    }

    disconnectedCallback() {
      this.observer.disconnect();
      cancelAnimationFrame(this.frame);
      this.frame = 0;
      this.visible = false;
    }

    attributeChangedCallback() { this.queue(); }

    get mood() { return this.getAttribute("mood") || "idle"; }

    queue() {
      if (this.visible && !this.frame) this.frame = requestAnimationFrame(now => this.tick(now));
    }

    tick(now) {
      this.frame = 0;
      if (!this.visible) return;
      const elapsed = now - (this.last ?? now - FRAME_MS);
      if (elapsed < FRAME_MS - 2) return this.queue();
      this.last = now;
      const dt = Math.min(elapsed / 1000, .1), still = calm();
      const ease = still ? 1 : 1 - Math.exp(-dt * 6);
      this.energy += ((this.mood === "thinking" ? 1 : 0) - this.energy) * ease;
      this.awake += ((this.mood === "asleep" ? 0 : 1) - this.awake) * ease;
      const box = this.getBoundingClientRect();
      if (!still) {
        this.time += dt * (1 + 2.6 * this.energy);
        let want = [0, 0];
        if (pointer && this.mood !== "asleep") {
          const d = [pointer[0] - box.left - box.width / 2, pointer[1] - box.top - box.height / 2];
          const length = Math.hypot(...d);
          if (length > 1) want = d.map(v => v * Math.min(1, length / 260) / length);
        }
        const follow = 1 - Math.exp(-dt * 7);
        this.look = this.look.map((v, i) => v + (want[i] - v) * follow);
      }
      this.draw(Math.min(box.width, box.height));
      if (!still) this.queue();
    }

    blob(ctx, c, r, wobble, speed, phase) {
      const a = this.time * .55, n = 72;
      ctx.beginPath();
      for (let i = 0; i < n; i++) {
        const th = i * 2 * Math.PI / n;
        const d = Math.sin(3 * th + speed * a + phase) * .5
          + Math.sin(2 * th - speed * 1.6 * a + phase * 2) * .35
          + Math.sin(5 * th + speed * 2.3 * a) * .15;
        const k = r * (1 + d * wobble);
        ctx.lineTo(c + Math.cos(th) * k, c + Math.sin(th) * k);
      }
      ctx.closePath();
    }

    draw(size) {
      if (!size) return;
      const scale = Math.min(devicePixelRatio || 1, 2), pixels = Math.round(size * scale);
      if (this.canvas.width !== pixels || this.canvas.height !== pixels) this.canvas.width = this.canvas.height = pixels;
      const ctx = this.canvas.getContext("2d");
      ctx.setTransform(pixels / size, 0, 0, pixels / size, 0, 0);
      ctx.clearRect(0, 0, size, size);

      const c = size / 2, r = size * .33 * (1 + Math.sin(this.time * 1.6) * .02);
      const main = mix(GRAY, MAIN, this.awake), partner = mix(GRAY, PARTNER, this.awake);
      const wobble = (.05 + .05 * this.energy) * (.3 + .7 * this.awake);

      const halo = ctx.createRadialGradient(c, c, c * .35, c, c, c);
      halo.addColorStop(0, rgba(main, .08 + .34 * this.awake));
      halo.addColorStop(1, rgba(main, 0));
      ctx.fillStyle = halo;
      ctx.fillRect(0, 0, size, size);

      ctx.fillStyle = rgba(main, .16);
      this.blob(ctx, c, r * 1.17, wobble * 1.5, 1, 1.4);
      ctx.fill();
      ctx.fillStyle = rgba(partner, .22);
      this.blob(ctx, c, r * 1.08, wobble * 1.2, 1.2, 3.1);
      ctx.fill();

      const lx = c - r * .36, ly = c - r * .48;
      const skin = ctx.createRadialGradient(lx, ly, 0, lx, ly, r * 1.9);
      skin.addColorStop(0, rgba(mix(main, WHITE, .62)));
      skin.addColorStop(.42, rgba(main));
      skin.addColorStop(1, rgba(mix(partner, BG, .15)));
      this.blob(ctx, c, r, wobble, .9, 0);
      ctx.fillStyle = skin;
      ctx.fill();
      ctx.save();
      ctx.clip();
      ctx.fillStyle = "rgba(255,255,255,.26)";
      ctx.beginPath();
      ctx.ellipse(c - r * .3, c - r * .62, r * .48, r * .21, 0, 0, 2 * Math.PI);
      ctx.fill();
      ctx.restore();

      // 約每四秒眨一次眼；不動的時候固定張開
      const blink = calm() ? 1 : this.time % 4.1;
      const open = this.awake * (blink < .16 ? Math.abs(blink - .08) / .08 : 1);
      ctx.fillStyle = EYE;
      for (const side of [-1, 1]) {
        const h = Math.max(r * .36 * open, r * .06), w = r * .19;
        ctx.beginPath();
        ctx.roundRect(c + this.look[0] * r * .2 + side * r * .3 - w / 2, c + this.look[1] * r * .2 + r * .06 - h / 2, w, h, Math.min(w, h) / 2);
        ctx.fill();
      }
      if (this.energy < .01) return;
      for (let i = 0; i < 3; i++) { // 思考時繞著轉的光點
        const a = this.time * 1.1 + i * 2 * Math.PI / 3, front = (Math.sin(a) + 1) / 2;
        ctx.fillStyle = rgba(partner, this.energy * (.35 + .65 * front));
        ctx.beginPath();
        ctx.arc(c + Math.cos(a) * r * 1.36, c + Math.sin(a) * r * .5, r * (.045 + .05 * front), 0, 2 * Math.PI);
        ctx.fill();
      }
    }
  }
  customElements.define("sinco-orb", SincoOrb);

  // 設定改變時叫醒所有角色重畫一次
  new MutationObserver(() => document.querySelectorAll("sinco-orb").forEach(orb => orb.queue()))
    .observe(root, { attributes: true, attributeFilter: ["class"] });

  // 功能方塊：一團光跟著滑鼠在方塊上移動（顏色在 style.css 的 .tile）
  addEventListener("pointermove", event => {
    const tile = event.target instanceof Element ? event.target.closest(".tile") : null;
    if (!tile) return;
    const box = tile.getBoundingClientRect();
    tile.style.setProperty("--x", `${event.clientX - box.left}px`);
    tile.style.setProperty("--y", `${event.clientY - box.top}px`);
  }, { passive: true });
})();
