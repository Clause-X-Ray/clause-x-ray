// Faint measurement grid behind the page, and a "lamp" that makes the grid lines near the
// pointer a little more visible.
//
// Why: the app is an X-ray reader; the grid is the light box the film (the document) lies
// on, and the lamp moving with the pointer is the light behind it. It stays decoration only:
// - it sits in a fixed layer behind everything (styles.css, .cx-grid); cards, text fields,
//   the reading column and header/footer have solid surfaces, so it never runs under text;
// - only the grid lines change, no glow, no colour on UI elements, no blur;
// - touch screens (no hover, coarse pointer) and "reduce motion" get the static grid and no
//   listener at all; the lamp also goes out while text is selected or a file is dragged in.
//
// Performance: one passive pointermove listener on the window, throttled to one update per
// animation frame, which writes two CSS variables on the lamp element directly. No React
// state, so no re-render per move; the mask moves on the compositor, the page does not
// re-layout.
import { useEffect, useRef } from "react";

export function BackgroundGrid() {
  const lamp = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const el = lamp.current;
    const finePointer = window.matchMedia("(hover: hover) and (pointer: fine)").matches;
    const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    if (!el || !finePointer || reduced) return;

    let frame = 0;
    let x = 0;
    let y = 0;
    const setOn = (on: boolean) => {
      el.dataset.on = String(on);
    };
    const update = () => {
      frame = 0;
      el.style.setProperty("--cx-x", `${x}px`);
      el.style.setProperty("--cx-y", `${y}px`);
      // Out while the user selects text: the lamp should not compete with the selection.
      const selecting = !(document.getSelection()?.isCollapsed ?? true);
      setOn(!selecting);
    };
    const onMove = (e: PointerEvent) => {
      if (e.pointerType !== "mouse" && e.pointerType !== "pen") return;
      x = e.clientX;
      y = e.clientY;
      if (!frame) frame = requestAnimationFrame(update);
    };
    // Pointer left the window (relatedTarget null on the document) or a file is dragged in
    // (no pointermove events arrive during a drag, so the lamp would freeze): fade out.
    const onOut = (e: MouseEvent) => {
      if (!e.relatedTarget) setOn(false);
    };
    const off = () => setOn(false);

    window.addEventListener("pointermove", onMove, { passive: true });
    document.addEventListener("mouseout", onOut, { passive: true });
    window.addEventListener("dragenter", off, { passive: true });
    window.addEventListener("blur", off);
    return () => {
      window.removeEventListener("pointermove", onMove);
      document.removeEventListener("mouseout", onOut);
      window.removeEventListener("dragenter", off);
      window.removeEventListener("blur", off);
      if (frame) cancelAnimationFrame(frame);
    };
  }, []);

  return (
    <div className="cx-grid" aria-hidden="true">
      <div className="cx-grid-lamp" ref={lamp} data-on="false" />
    </div>
  );
}
