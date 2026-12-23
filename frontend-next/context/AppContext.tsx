'use client'

import React, { createContext, useContext, useState, useCallback } from 'react'
import type { PatientData, PredictionResult, RecommendResult, Exclusions, UncertainMap } from '@/types'

// ─── Default patient (healthy preset) ────────────────────────────────────────
const DEFAULT_PATIENT: PatientData = {
  age: '',
  sex_male: '',
  has_htn: false,
  has_dm: false,
  has_ckd: false,
  serum_sodium: '',
  serum_potassium: '',
  creatinine: '',
  egfr: '',
  hba1c: '',
  fbs: '',
  sbp: '',
  dbp: '',
  bmi: '',
}

// ─── Context shape ────────────────────────────────────────────────────────────
interface AppContextValue {
  patientData: PatientData
  setPatientData: React.Dispatch<React.SetStateAction<PatientData>>

  predictionResult: PredictionResult | null
  setPredictionResult: React.Dispatch<React.SetStateAction<PredictionResult | null>>

  selectedIngredients: string[]
  setSelectedIngredients: React.Dispatch<React.SetStateAction<string[]>>
  addIngredient: (name: string) => void
  removeIngredient: (name: string) => void

  exclusions: Exclusions
  setExclusions: React.Dispatch<React.SetStateAction<Exclusions>>

  recommendResult: RecommendResult | null
  setRecommendResult: React.Dispatch<React.SetStateAction<RecommendResult | null>>

  recipeOutput: string
  setRecipeOutput: React.Dispatch<React.SetStateAction<string>>

  /** foods confirmed (or marked "not sure") in the fridge scanner; only these are ever added */
  addConfirmedDetections: (entries: { name: string; candidates?: string[] }[]) => void
  /** foods the user marked "not sure": name -> candidates (sent to the API; most restrictive limit used) */
  uncertain: UncertainMap
}

const AppContext = createContext<AppContextValue | null>(null)

// ─── Provider ─────────────────────────────────────────────────────────────────
export function AppProvider({ children }: { children: React.ReactNode }) {
  const [patientData, setPatientData] = useState<PatientData>(DEFAULT_PATIENT)
  const [predictionResult, setPredictionResult] = useState<PredictionResult | null>(null)
  const [selectedIngredients, setSelectedIngredients] = useState<string[]>([])
  const [recommendResult, setRecommendResult] = useState<RecommendResult | null>(null)
  const [exclusions, setExclusions] = useState<Exclusions>({ groups: [], terms: [] })
  const [recipeOutput, setRecipeOutput] = useState<string>('')
  const [uncertain, setUncertain] = useState<UncertainMap>({})

  const addIngredient = useCallback((name: string) => {
    setSelectedIngredients((prev) =>
      prev.includes(name) ? prev : [...prev, name],
    )
  }, [])

  const removeIngredient = useCallback((name: string) => {
    setSelectedIngredients((prev) => prev.filter((i) => i !== name))
    setUncertain((prev) => {
      const { [name]: _removed, ...rest } = prev
      return rest
    })
  }, [])

  const addConfirmedDetections = useCallback((entries: { name: string; candidates?: string[] }[]) => {
    setSelectedIngredients((prev) => {
      const next = [...prev]
      entries.forEach((e) => {
        if (!next.includes(e.name)) next.push(e.name)
      })
      return next
    })
    setUncertain((prev) => {
      const next = { ...prev }
      entries.forEach((e) => {
        if (e.candidates && e.candidates.length > 1) next[e.name] = e.candidates
        else delete next[e.name]
      })
      return next
    })
  }, [])

  return (
    <AppContext.Provider
      value={{
        patientData,
        setPatientData,
        predictionResult,
        setPredictionResult,
        selectedIngredients,
        setSelectedIngredients,
        addIngredient,
        removeIngredient,
        exclusions,
        setExclusions,
        recommendResult,
        setRecommendResult,
        recipeOutput,
        setRecipeOutput,
        addConfirmedDetections,
        uncertain,
      }}
    >
      {children}
    </AppContext.Provider>
  )
}

// ─── Hook ─────────────────────────────────────────────────────────────────────
export function useApp() {
  const ctx = useContext(AppContext)
  if (!ctx) throw new Error('useApp must be used inside <AppProvider>')
  return ctx
}
