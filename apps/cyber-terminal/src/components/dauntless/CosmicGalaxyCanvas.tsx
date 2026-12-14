"use client";

import { useEffect, useRef } from "react";

interface Star {
  dist: number;
  angle: number;
  speed: number;
  size: number;
  alpha: number;
  twinklePhase: number;
  color: string;
}

export function CosmicGalaxyCanvas({ warpSignal }: { warpSignal: number }) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const warpBoostRef = useRef(0);
  const mouseRef = useRef({ x: 0, y: 0, tx: 0, ty: 0 });
  const sizeRef = useRef({ w: 1280, h: 800 });

  useEffect(() => {
    if (warpSignal > 0) {
      warpBoostRef.current = 0.85;
    }
  }, [warpSignal]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d", { alpha: false });
    if (!ctx) return;

    let animId = 0;
    const STAR_COUNT = 720;
    const arms = 3;

    const stars: Star[] = Array.from({ length: STAR_COUNT }, (_, i) => {
      const dist = Math.pow(Math.random(), 0.72);
      const armOffset = ((i % arms) * Math.PI * 2) / arms;
      const spin = dist * 4.35;
      const scatter = (Math.random() - 0.5) * (0.4 + dist * 0.62);
      const angle = armOffset + spin + scatter;

      const roll = Math.random();
      let color = "235, 244, 255";
      if (roll > 0.76) color = "130, 238, 255";
      else if (roll > 0.52) color = "188, 148, 255";
      else if (roll > 0.45) color = "255, 136, 195";

      return {
        dist,
        angle,
        speed: (0.00028 + (1 - dist) * 0.00068) * (Math.random() * 0.35 + 0.82),
        size:
          Math.random() < 0.06
            ? Math.random() * 1.7 + 1.0
            : Math.random() * 1.05 + 0.35,
        alpha: Math.random() * 0.62 + 0.22,
        twinklePhase: Math.random() * Math.PI * 2,
        color,
      };
    });

    const nebulae = [
      { rx: -0.18, ry: -0.12, radius: 0.46, r: 88, g: 42, b: 170, a: 0.15, drift: 0.00018 },
      { rx: 0.22, ry: 0.14, radius: 0.44, r: 18, g: 132, b: 192, a: 0.13, drift: -0.00022 },
      { rx: 0.02, ry: 0.01, radius: 0.3, r: 148, g: 92, b: 230, a: 0.13, drift: 0.00026 },
      { rx: -0.26, ry: 0.22, radius: 0.38, r: 44, g: 34, b: 122, a: 0.14, drift: 0.00016 },
      { rx: 0.25, ry: -0.22, radius: 0.34, r: 188, g: 50, b: 114, a: 0.08, drift: -0.0002 },
      { rx: -0.05, ry: -0.26, radius: 0.32, r: 28, g: 178, b: 215, a: 0.09, drift: 0.00024 },
    ];

    const syncSize = () => {
      // Cap DPR at 1.5 for crisp 60fps rendering without fan spin
      const dpr = Math.min(window.devicePixelRatio || 1, 1.5);
      const cssW = Math.max(1, Math.floor(window.innerWidth));
      const cssH = Math.max(1, Math.floor(window.innerHeight));
      sizeRef.current = { w: cssW, h: cssH };
      canvas.width = Math.floor(cssW * dpr);
      canvas.height = Math.floor(cssH * dpr);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    };

    const onMouseMove = (e: MouseEvent) => {
      const { w, h } = sizeRef.current;
      mouseRef.current.tx = (e.clientX / w - 0.5) * 2;
      mouseRef.current.ty = (e.clientY / h - 0.5) * 2;
    };

    syncSize();
    window.addEventListener("resize", syncSize, { passive: true });
    window.addEventListener("mousemove", onMouseMove, { passive: true });

    let tick = 0;
    const render = () => {
      tick += 1;
      const { w, h } = sizeRef.current;

      mouseRef.current.x += (mouseRef.current.tx - mouseRef.current.x) * 0.04;
      mouseRef.current.y += (mouseRef.current.ty - mouseRef.current.y) * 0.04;

      warpBoostRef.current *= 0.91;
      if (warpBoostRef.current < 0.002) warpBoostRef.current = 0;
      const warp = warpBoostRef.current;

      ctx.globalCompositeOperation = "source-over";
      ctx.fillStyle = "#030309";
      ctx.fillRect(0, 0, w, h);

      const cx = w * 0.5 + mouseRef.current.x * 24;
      const cy = h * 0.48 + mouseRef.current.y * 18;
      const maxSpan = Math.max(w, h) * 0.66;

      ctx.globalCompositeOperation = "screen";
      for (let i = 0; i < nebulae.length; i++) {
        const n = nebulae[i];
        const phase = tick * n.drift;
        const nx = cx + (n.rx * Math.cos(phase) - n.ry * Math.sin(phase)) * w * 0.65;
        const ny = cy + (n.rx * Math.sin(phase) + n.ry * Math.cos(phase)) * h * 0.6;
        const nr = n.radius * Math.max(w, h) * (1 + warp * 0.12);

        const grad = ctx.createRadialGradient(nx, ny, 0, nx, ny, nr);
        const boostAlpha = Math.min(0.28, n.a + warp * 0.05);
        grad.addColorStop(0, `rgba(${n.r}, ${n.g}, ${n.b}, ${boostAlpha})`);
        grad.addColorStop(0.5, `rgba(${n.r}, ${n.g}, ${n.b}, ${boostAlpha * 0.36})`);
        grad.addColorStop(1, "rgba(3, 3, 9, 0)");

        ctx.fillStyle = grad;
        ctx.beginPath();
        ctx.arc(nx, ny, nr, 0, Math.PI * 2);
        ctx.fill();
      }

      const coreGrad = ctx.createRadialGradient(cx, cy, 0, cx, cy, maxSpan * 0.3);
      coreGrad.addColorStop(0, `rgba(210, 230, 255, ${0.09 + warp * 0.09})`);
      coreGrad.addColorStop(0.38, `rgba(130, 175, 255, ${0.05 + warp * 0.05})`);
      coreGrad.addColorStop(1, "rgba(3, 3, 9, 0)");
      ctx.fillStyle = coreGrad;
      ctx.beginPath();
      ctx.arc(cx, cy, maxSpan * 0.3, 0, Math.PI * 2);
      ctx.fill();

      for (let i = 0; i < STAR_COUNT; i++) {
        const s = stars[i];
        s.angle += s.speed * (1 + warp * 12);

        const r = s.dist * maxSpan;
        const rawX = Math.cos(s.angle) * r;
        const rawY = Math.sin(s.angle) * r * 0.56;
        const tilt = -0.3;
        const px =
          cx +
          rawX * Math.cos(tilt) -
          rawY * Math.sin(tilt) +
          mouseRef.current.x * (1 - s.dist) * 16;
        const py =
          cy +
          rawX * Math.sin(tilt) +
          rawY * Math.cos(tilt) +
          mouseRef.current.y * (1 - s.dist) * 12;

        if (px < -32 || px > w + 32 || py < -32 || py > h + 32) continue;

        const twinkle = 0.78 + 0.22 * Math.sin(tick * 0.028 + s.twinklePhase);
        const alpha = Math.min(1, s.alpha * twinkle + warp * 0.22);

        if (warp > 0.04) {
          const dx = px - cx;
          const dy = py - cy;
          const lenScale = 1 - warp * 0.075 * (0.3 + s.dist);
          ctx.strokeStyle = `rgba(${s.color}, ${alpha * 0.85})`;
          ctx.lineWidth = s.size * (1 + warp * 0.4);
          ctx.beginPath();
          ctx.moveTo(cx + dx * lenScale, cy + dy * lenScale);
          ctx.lineTo(px, py);
          ctx.stroke();
        } else {
          ctx.fillStyle = `rgba(${s.color}, ${alpha})`;
          ctx.beginPath();
          ctx.arc(px, py, s.size, 0, Math.PI * 2);
          ctx.fill();
        }
      }

      ctx.globalCompositeOperation = "source-over";
      animId = requestAnimationFrame(render);
    };

    animId = requestAnimationFrame(render);
    return () => {
      cancelAnimationFrame(animId);
      window.removeEventListener("resize", syncSize);
      window.removeEventListener("mousemove", onMouseMove);
    };
  }, []);

  return (
    <canvas
      ref={canvasRef}
      aria-hidden="true"
      className="fixed inset-0 w-full h-full z-0 pointer-events-none"
    />
  );
}
