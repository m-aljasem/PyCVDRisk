// Evidence levels as coloured badges, in the paper's palette: A indigo, B amber, C emerald.
// Text colours keep WCAG AA contrast: white on #4F46E5 is 6.3:1; #0F172A on #F59E0B is 8.3:1 and on #10B981 is 7.0:1.
const LEVEL: Record<string, { bg: string; fg: string; name: string }> = {
  A: { bg: '#4F46E5', fg: '#FFFFFF', name: "developers' executable software" },
  B: { bg: '#F59E0B', fg: '#0F172A', name: 'independent executable implementation' },
  C: { bg: '#10B981', fg: '#0F172A', name: "developers' fixed material" },
}

export default function EvidenceBadges({ evidence }: { evidence: string }) {
  const levels = ['A', 'B', 'C'].filter(l => new RegExp(`\\b${l}\\b`).test(evidence))
  return (
    <span className="inline-flex gap-1" aria-label={`Evidence: ${evidence}`}>
      {levels.map(l => (
        <span key={l} title={`Level ${l}: ${LEVEL[l].name}`}
              className="text-xs font-bold w-5 h-5 inline-flex items-center justify-center rounded"
              style={{ backgroundColor: LEVEL[l].bg, color: LEVEL[l].fg }}>
          {l}
        </span>
      ))}
    </span>
  )
}
