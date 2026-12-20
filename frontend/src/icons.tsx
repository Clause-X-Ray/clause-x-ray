// The logo and the few functional icons, as inline SVG (the design allows no icon font and
// the page loads nothing from outside). All icons are decorative (aria-hidden): the text or
// aria-label next to them carries the meaning. Colours come from currentColor or the
// --cx-logo-* tokens, so they follow the colour scheme.

/** Logo mark from the Stitch logo sheet: a page with a folded corner, five text lines and
 * a scan line across it. Same geometry as public/favicon.svg. */
export function LogoMark({ size = 24 }: { size?: number }) {
  // The 16 px variant of the sheet uses slightly thicker strokes to stay crisp.
  const small = size <= 16;
  const ink = { stroke: "var(--cx-logo-ink)", strokeWidth: small ? 1.5 : 1.35 };
  const accent = "var(--cx-logo-accent)";
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 24 24"
      fill="none"
      strokeLinecap="square"
      aria-hidden="true"
      focusable="false"
    >
      <path d="M5 2.5H15.5L19.5 6.5V21.5H5V2.5Z" {...ink} strokeWidth={small ? 1.6 : 1.35} strokeLinejoin="miter" />
      <path d="M15.5 2.5V6.5H19.5" {...ink} strokeWidth={small ? 1.6 : 1.35} strokeLinejoin="miter" />
      <line x1="8" y1="8" x2="13.5" y2="8" {...ink} />
      <line x1="8" y1="10.75" x2="16.5" y2="10.75" {...ink} />
      <line x1="8" y1="13.75" x2="14.5" y2="13.75" stroke={accent} strokeWidth={small ? 2.1 : 1.9} />
      <line x1="8" y1="16.5" x2="16" y2="16.5" {...ink} />
      <line x1="8" y1="19.25" x2="12" y2="19.25" {...ink} />
      <line x1="2.5" y1="13.75" x2="21.5" y2="13.75" stroke={accent} strokeWidth={small ? 1.05 : 0.9} />
    </svg>
  );
}

interface IconProps {
  size?: number;
}

/** "i" in a circle, for the calm notices (support scope, language warning). */
export function InfoIcon({ size = 16 }: IconProps) {
  return (
    <svg width={size} height={size} viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.5" aria-hidden="true" focusable="false">
      <circle cx="8" cy="8" r="6.25" />
      <line x1="8" y1="7.25" x2="8" y2="11.25" strokeLinecap="round" />
      <circle cx="8" cy="5" r="0.75" fill="currentColor" stroke="none" />
    </svg>
  );
}

/** Arrow into a tray, for the drop zone. */
export function UploadIcon({ size = 24 }: IconProps) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true" focusable="false">
      <path d="M12 15V4m0 0l-4 4m4-4l4 4" />
      <path d="M4 16v2.5A1.5 1.5 0 005.5 20h13a1.5 1.5 0 001.5-1.5V16" />
    </svg>
  );
}

/** Chevron left, for "Zurück zur Startseite". */
export function BackIcon({ size = 16 }: IconProps) {
  return (
    <svg width={size} height={size} viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true" focusable="false">
      <path d="M10 3L5 8l5 5" />
    </svg>
  );
}

/** Diagonal hatching, the design's sign for "unsure" (in the strip and on the chip). */
export function HatchIcon({ size = 12 }: IconProps) {
  return (
    <svg width={size} height={size} viewBox="0 0 12 12" stroke="currentColor" strokeWidth="1.2" aria-hidden="true" focusable="false">
      <line x1="0" y1="12" x2="12" y2="0" />
      <line x1="0" y1="6" x2="6" y2="0" />
      <line x1="6" y1="12" x2="12" y2="6" />
    </svg>
  );
}

/** Question mark in a circle, for "So funktioniert es". */
export function HelpIcon({ size = 16 }: IconProps) {
  return (
    <svg width={size} height={size} viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" aria-hidden="true" focusable="false">
      <circle cx="8" cy="8" r="6.25" />
      <path d="M6.25 6.25a1.75 1.75 0 113 1.25c-.6.45-1.25.8-1.25 1.75" />
      <circle cx="8" cy="11.5" r="0.75" fill="currentColor" stroke="none" />
    </svg>
  );
}

/** Arrow down onto a line, for "App herunterladen". */
export function DownloadIcon({ size = 16 }: IconProps) {
  return (
    <svg width={size} height={size} viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true" focusable="false">
      <path d="M8 2.5v8m0 0L4.75 7.25M8 10.5l3.25-3.25" />
      <path d="M3 13.5h10" />
    </svg>
  );
}
