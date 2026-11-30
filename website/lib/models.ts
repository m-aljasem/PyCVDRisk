import data from '@/data/models.json'
import photos from '@/data/photos.json'

export type Model = (typeof data.models)[number]
export type Photo = (typeof photos)[keyof typeof photos]

export const models: Model[] = data.models
export const groups = data.groups as Record<string, string>
export const packageVersion = data.version
export const counts = data.counts
export const photoFor = (key: string): Photo => (photos as Record<string, Photo>)[key]
export const photoCredits = photos as Record<string, Photo>

// Evidence levels (website/data/evidence.json): A developers' executable code, calculator or spreadsheet; B independent
// package; C developers' fixed material (charts, printed tables, worked examples, rule definitions).
// strongest: A for the whole score, or B and C both
export const referenceVerified = (m: Model) => m.strongest
export const evidenceLabel = (m: Model) =>
  `${referenceVerified(m) ? 'Verified against the developers\' software, or an independent package and the developers\' material' : 'Checked against the developers\' published material'} (evidence ${m.evidence})`
