/** Line icons drawn for this project on a 24-unit grid. */
const PATHS = {
  studio: "M4 5.5c3-1.5 6-1 8 1 2-2 5-2.500 8-1V19c-3-1.500-6-1-8 1-2-2-5-2.500-8-1zM12 6.500V20",
  observatory: "M3 8h18M7 8v5a4 4 0 0 0 4 4h2a4 4 0 0 0 4-4V8M7 6.500v3M17 6.500v3",
  evidence: "M12 4v5M12 15v5M4.500 7.500l5 3M14.500 13.500l5 3M19.500 7.500l-5 3M9.500 13.500l-5 3",
  verification: "M12 3l7 3v5c0 5-3 8-7 10-4-2-7-5-7-10V6zM8.500 12l2.500 2.500L15.500 10",
  review: "M9 11a3.500 3.500 0 1 0 0-7 3.500 3.500 0 0 0 0 7zM3 20c0-4 2.500-6 6-6 1.500 0 2.800.4 3.800 1.200M14.500 18l2 2 4-4.500",
  evaluation: "M4 20V4M4 20h16M8 16v-4M12 16V8M16 16v-6",
  plus: "M12 5v14M5 12h14",
} as const;
export type IconName = keyof typeof PATHS;
export function Icon({ name }: { name: IconName }) {
  return <svg viewBox="0 0 24 24" width="20" height="20" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"><path d={PATHS[name]} /></svg>;
}
export function Logo() {
  return (
    <svg viewBox="0 0 32 20" width="32" height="20" aria-hidden="true">
      <path d="M2 5h28M8 5v6a5 5 0 0 0 5 5h4a5 5 0 0 0 5-5V5" fill="none" stroke="var(--rail)" strokeWidth="3" /><circle cx="22" cy="5" r="4" fill="var(--human)" />
    </svg>
  );
}
