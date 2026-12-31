'use client'

import React, { useMemo } from 'react'
import {
  RadarChart,
  Radar,
  PolarGrid,
  PolarAngleAxis,
  ResponsiveContainer,
} from 'recharts'
import { useApp } from '@/context/AppContext'
import MissingInputsNotice from '@/components/MissingInputsNotice'
import type { RiskLabel, TargetName } from '@/types'

// ─── Helpers ──────────────────────────────────────────────────────────────────
const RISK_COLORS: Record<RiskLabel, string> = {
  low: '#34d399',
  moderate: '#fbbf24',
  high: '#f87171',
}

const RISK_BG: Record<RiskLabel, string> = {
  low: 'rgba(52,211,153,0.08)',
  moderate: 'rgba(251,191,36,0.08)',
  high: 'rgba(248,113,113,0.08)',
}

const TARGET_LABELS: Record<TargetName, string> = {
  sodium_sensitivity: 'Sodium proxy',
  potassium_sensitivity: 'Potassium proxy',
  protein_restriction: 'Protein proxy',
  carb_sensitivity: 'Carbohydrate proxy',
}

const FEATURE_LABELS: Record<string, string> = {
  age: 'Age',
  sex_male: 'Sex',
  has_htn: 'Hypertension',
  has_dm: 'Diabetes',
  has_ckd: 'CKD',
  serum_sodium: 'Serum sodium',
  serum_potassium: 'Serum potassium',
  creatinine: 'Creatinine',
  egfr: 'eGFR',
  hba1c: 'HbA1c',
  fbs: 'Fasting glucose',
  sbp: 'Systolic BP',
  dbp: 'Diastolic BP',
  bmi: 'BMI',
}

/** Key labs come back as null (or "None/None" for blood pressure) when the user left them empty. */
function labText(v: number | string | null): string {
  if (v === null || v === '') return 'not provided'
  const s = String(v)
  return s === 'None/None' ? 'not provided' : s.replace('None', '–')
}

function topDrivers(attribution?: Record<string, number>): [string, number][] {
  return Object.entries(attribution ?? {})
    .filter(([, w]) => w > 0)
    .sort((a, b) => b[1] - a[1])
    .slice(0, 3)
}

function capitalize(s: string) {
  return s.charAt(0).toUpperCase() + s.slice(1)
}

function RiskBadge({ label }: { label: RiskLabel }) {
  return (
    <span
      className={[
        'inline-flex items-center px-2.5 py-0.5 rounded-full text-[11px] font-semibold',
        `badge-${label}`,
      ].join(' ')}
    >
      {capitalize(label)}
    </span>
  )
}

// ─── Custom Radar dot ─────────────────────────────────────────────────────────
function GlowDot({ cx = 0, cy = 0, color = '#34d59a' }: { cx?: number; cy?: number; color?: string; [key: string]: unknown }) {
  return (
    <g>
      <circle cx={cx} cy={cy} r={5} fill={color} opacity={0.9} />
      <circle cx={cx} cy={cy} r={9} fill="none" stroke={color} strokeWidth={1} opacity={0.4} />
    </g>
  )
}

// Severity on the 0-2 scale. Prefer the backend's calibrated score; the fallback converts the
// percentage probabilities the API returns (0-100) back to fractions before weighting.
function severityOf(info: {
  severity_score?: number
  probabilities: { low: number; moderate: number; high: number }
}): number {
  if (typeof info.severity_score === 'number') return info.severity_score
  const p = info.probabilities
  return (p.moderate + 2 * p.high) / 100
}

// ─── Component ────────────────────────────────────────────────────────────────
export default function RiskDashboard() {
  const { predictionResult, patientData } = useApp()

  const radarData = useMemo(() => {
    if (!predictionResult) return []
    return (Object.entries(predictionResult.risk_levels) as [TargetName, (typeof predictionResult.risk_levels)[TargetName]][]).map(
      ([target, info]) => {
        const score = severityOf(info)
        return {
          subject: TARGET_LABELS[target],
          score: Math.round(score * 100) / 100,
          fullMark: 2,
        }
      },
    )
  }, [predictionResult])

  const maxScore = useMemo(() => {
    if (!radarData.length) return 0
    return Math.max(...radarData.map(d => d.score))
  }, [radarData])

  const radarColor = '#8a8f98'

  if (!predictionResult) return null

  const { risk_levels, patient_summary } = predictionResult
  const riskEntries = Object.entries(risk_levels) as [TargetName, (typeof risk_levels)[TargetName]][]

  return (
    <section id="risk-analysis" className="px-6 md:px-8 py-10 space-y-8 animate-fade-in">
      <div>
        <div className="section-label mb-2">Outcome-risk proxy results</div>
        <h2 className="text-[20px] font-bold text-text-primary">Risk Analysis</h2>
      </div>

      <MissingInputsNotice warnings={predictionResult.input_warnings} />

      {/* Patient summary strip */}
      <div className="card">
        <div className="section-label mb-3">Patient Summary</div>
        <div className="flex flex-wrap gap-2">
          <span className="chip">
            Age {patient_summary.age} · {patient_summary.sex}
          </span>
          {Object.entries(patient_summary.conditions)
            .filter(([, v]) => v)
            .map(([cond]) => (
              <span key={cond} className="chip chip-accent">
                {cond}
              </span>
            ))}
          {Object.entries(patient_summary.key_labs).map(([k, v]) => (
            <span key={k} className="chip">
              <span className="text-text-muted mr-1">{k}:</span>
              <span className="text-text-primary font-medium">{labText(v)}</span>
            </span>
          ))}
        </div>
      </div>

      {/* Main grid: radar + risk cards */}
      <div className="grid grid-cols-1 xl:grid-cols-2 gap-6">
        {/* Radar chart */}
        <div className="card flex flex-col">
          <div className="section-label mb-4">Nutrient Risk Radar</div>
          <div className="flex-1 min-h-[300px] radar-glow">
            <ResponsiveContainer width="100%" height={320}>
              <RadarChart data={radarData} margin={{ top: 20, right: 30, bottom: 20, left: 30 }}>
                <defs>
                  <radialGradient id="radarFill" cx="50%" cy="50%" r="50%">
                    <stop offset="0%" stopColor={radarColor} stopOpacity={0.30} />
                    <stop offset="100%" stopColor={radarColor} stopOpacity={0.04} />
                  </radialGradient>
                  <filter id="radarGlow">
                    <feGaussianBlur stdDeviation="3" result="coloredBlur" />
                    <feMerge>
                      <feMergeNode in="coloredBlur" />
                      <feMergeNode in="SourceGraphic" />
                    </feMerge>
                  </filter>
                </defs>
                <PolarGrid
                  gridType="polygon"
                  stroke="#303236"
                  strokeWidth={1}
                />
                <PolarAngleAxis
                  dataKey="subject"
                  tick={{ fill: '#8a8f98', fontSize: 12, fontFamily: 'Inter' }}
                  tickLine={false}
                />
                <Radar
                  name="Severity Score"
                  dataKey="score"
                  stroke={radarColor}
                  strokeWidth={2}
                  fill="url(#radarFill)"
                  filter="url(#radarGlow)"
                  dot={<GlowDot color={radarColor} />}
                />
              </RadarChart>
            </ResponsiveContainer>
          </div>
          <div className="flex items-center justify-between text-[11px] text-text-muted pt-2 border-t border-[#303236]">
            <span>Score 0 = Low risk</span>
            <span className="text-accent">Score 2 = High risk</span>
          </div>
        </div>

        {/* Risk cards grid */}
        <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
        {riskEntries.map(([target, info]) => {
          const score = severityOf(info)
          const drivers = topDrivers(info.feature_attribution)
          return (
            <div
              key={target}
              className="relative overflow-hidden rounded-[4px] border p-4 flex flex-col gap-3 transition-all duration-200 hover:scale-[1.01]"
              style={{
                backgroundColor: RISK_BG[info.label],
                borderColor: RISK_COLORS[info.label] + '40',
              }}
            >
              {/* Left accent bar */}
              <div
                className="absolute left-0 top-0 bottom-0 w-[3px]"
                style={{ backgroundColor: RISK_COLORS[info.label] }}
              />

              <div className="flex items-start justify-between gap-2 pl-2">
                <div>
                  <div className="text-[11px] text-text-muted mb-0.5">
                    {TARGET_LABELS[target]}
                  </div>
                  <div className="text-[15px] font-bold text-text-primary leading-tight">
                    {info.display_name}
                  </div>
                </div>
                <RiskBadge label={info.label} />
              </div>

              <div className="pl-2 space-y-2">
                {/* Confidence bar */}
                <div>
                  <div className="flex justify-between text-[11px] mb-1">
                    <span className="text-text-muted">Confidence</span>
                    <span className="font-semibold" style={{ color: RISK_COLORS[info.label] }}>
                      {info.confidence.toFixed(1)}%
                    </span>
                  </div>
                  <div className="h-1.5 rounded-full bg-[#303236] overflow-hidden">
                    <div
                      className="h-full rounded-full transition-all duration-700"
                      style={{
                        width: `${info.confidence}%`,
                        backgroundColor: RISK_COLORS[info.label],
                      }}
                    />
                  </div>
                </div>

                {/* Severity score */}
                <div className="flex justify-between text-[11px]">
                  <span className="text-text-muted">Severity Score</span>
                  <span className="font-mono font-semibold text-text-primary">
                    {score.toFixed(3)}
                  </span>
                </div>

                {/* Predicted outcome-risk description (not a dietary prescription) */}
                <p className="text-[11px] text-text-secondary leading-relaxed">
                  {info.clinical_note}
                </p>

                {/* What the model relied on for this patient (attribution shares, not causes) */}
                {drivers.length > 0 && (
                  <div className="pt-2 border-t border-[#303236]">
                    <div className="text-[10px] text-text-muted mb-1">Main model drivers</div>
                    <ul className="space-y-0.5">
                      {drivers.map(([feature, weight]) => (
                        <li key={feature} className="flex justify-between text-[11px]">
                          <span className="text-text-secondary">{FEATURE_LABELS[feature] ?? feature}</span>
                          <span className="font-mono text-text-primary">{Math.round(weight * 100)}%</span>
                        </li>
                      ))}
                    </ul>
                  </div>
                )}
              </div>
            </div>
          )
        })}
      </div>
      </div>
    </section>
  )
}
