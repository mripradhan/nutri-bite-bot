import type {
  PatientData,
  PatientPayload,
  PredictionResult,
  RecommendResult,
  DetectResult,
  ModelInfo,
  IngredientsListResult,
  Exclusions,
  AllergenGroup,
  RecipeResult,
  UncertainMap,
  Blank,
} from '@/types'

const API_BASE =
  process.env.NEXT_PUBLIC_API_BASE ?? 'https://nutri-bite-bot.onrender.com'

// ─── Wake-up Banner ─────────────────────────────────────────────────────────
// Exported so the hook can subscribe
type WakeUpListener = (show: boolean) => void
const wakeUpListeners: WakeUpListener[] = []

export function subscribeToWakeUp(fn: WakeUpListener) {
  wakeUpListeners.push(fn)
  return () => {
    const idx = wakeUpListeners.indexOf(fn)
    if (idx !== -1) wakeUpListeners.splice(idx, 1)
  }
}

function notifyWakeUp(show: boolean) {
  wakeUpListeners.forEach((fn) => fn(show))
}

/** The API reports problems (e.g. a missing required input) as {"error": "..."}; show that text. */
function serverMessage(body: string): string | null {
  try {
    const error = JSON.parse(body)?.error
    return typeof error === 'string' ? error : null
  } catch {
    return null
  }
}

// ─── Core fetch wrapper ──────────────────────────────────────────────────────
async function apiFetch<T>(
  path: string,
  init?: RequestInit,
): Promise<T> {
  let timerFired = false
  const timer = setTimeout(() => {
    timerFired = true
    notifyWakeUp(true)
  }, 4000)

  try {
    const res = await fetch(`${API_BASE}${path}`, {
      ...init,
      headers: {
        ...(init?.headers ?? {}),
        // Don't set Content-Type for FormData — browser sets it with boundary
        ...(init?.body instanceof FormData
          ? {}
          : { 'Content-Type': 'application/json' }),
      },
    })

    clearTimeout(timer)
    if (timerFired) notifyWakeUp(false)

    if (!res.ok) {
      const text = await res.text()
      throw new Error(serverMessage(text) ?? `The server returned an error (HTTP ${res.status}).`)
    }

    return (await res.json()) as T
  } catch (err) {
    clearTimeout(timer)
    if (timerFired) notifyWakeUp(false)
    throw err
  }
}

// ─── Patient payload conversion ──────────────────────────────────────────────
export function toPayload(p: PatientData): PatientPayload {
  // An empty field is sent as null (missing), never as 0: the API then applies its missing-input policy.
  const num = (v: number | Blank): number | null => (v === '' ? null : v)
  return {
    age: num(p.age),
    sex_male: num(p.sex_male),
    serum_sodium: num(p.serum_sodium),
    serum_potassium: num(p.serum_potassium),
    creatinine: num(p.creatinine),
    egfr: num(p.egfr),
    hba1c: num(p.hba1c),
    fbs: num(p.fbs),
    sbp: num(p.sbp),
    dbp: num(p.dbp),
    bmi: num(p.bmi),
    has_htn: p.has_htn ? 1 : 0,
    has_dm: p.has_dm ? 1 : 0,
    has_ckd: p.has_ckd ? 1 : 0,
  }
}

// ─── API calls ────────────────────────────────────────────────────────────────

export async function apiPredict(patient: PatientData): Promise<PredictionResult> {
  return apiFetch<PredictionResult>('/api/predict', {
    method: 'POST',
    body: JSON.stringify(toPayload(patient)),
  })
}

/**
 * Ingredient entries for the API. A plain string is a food the user typed or confirmed; a food the
 * user marked "not sure" after detection is sent with its candidates, and the backend then uses the
 * most restrictive limit of all of them (Revision 4, C4).
 */
export function ingredientPayload(names: string[], uncertain: UncertainMap = {}) {
  return names.map((n) =>
    uncertain[n] ? { name: n, confirmed: true, source: 'detector', candidates: uncertain[n] } : n,
  )
}

export async function apiRecommend(
  patient: PatientData,
  ingredients: string[],
  exclusions: Exclusions = { groups: [], terms: [] },
  uncertain: UncertainMap = {},
): Promise<RecommendResult> {
  return apiFetch<RecommendResult>('/api/recommend', {
    method: 'POST',
    body: JSON.stringify({
      patient: toPayload(patient),
      ingredients: ingredientPayload(ingredients, uncertain),
      allergies: exclusions.groups,
      exclusion_terms: exclusions.terms,
    }),
  })
}

export interface RecipeRequestBody {
  patient: PatientPayload
  ingredients: string[]
  equipment: string
  cuisine: string
  time_constraint: string
  exclusions?: Exclusions
  uncertain?: UncertainMap
}

export async function apiGenerateRecipe(body: RecipeRequestBody): Promise<RecipeResult> {
  // The backend reads `time_limit`, not `time_constraint`
  const backendBody = {
    patient: body.patient,
    ingredients: ingredientPayload(body.ingredients, body.uncertain),
    equipment: body.equipment,
    cuisine: body.cuisine,
    time_limit: body.time_constraint,
    allergies: body.exclusions?.groups ?? [],
    exclusion_terms: body.exclusions?.terms ?? [],
  }
  return apiFetch<RecipeResult>('/api/generate-recipe', {
    method: 'POST',
    body: JSON.stringify(backendBody),
  })
}

export async function apiDetect(imageFile: File): Promise<DetectResult> {
  const fd = new FormData()
  fd.append('image', imageFile)
  return apiFetch<DetectResult>('/api/detect', {
    method: 'POST',
    body: fd,
  })
}

export async function apiIngredients(query?: string): Promise<IngredientsListResult> {
  const qs = query ? `?q=${encodeURIComponent(query)}` : ''
  return apiFetch<IngredientsListResult>(`/api/ingredients${qs}`)
}

export async function apiAllergenGroups(): Promise<{ groups: AllergenGroup[] }> {
  return apiFetch<{ groups: AllergenGroup[] }>('/api/allergen-groups')
}

export async function apiModelInfo(): Promise<ModelInfo> {
  return apiFetch<ModelInfo>('/api/model-info')
}
