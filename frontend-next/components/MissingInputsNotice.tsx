import React from 'react'
import type { InputWarning } from '@/types'

/** Lists the clinical values the user left empty and what the API used instead. */
export default function MissingInputsNotice({ warnings }: { warnings?: InputWarning[] }) {
  if (!warnings?.length) return null
  return (
    <div className="p-3 rounded-[4px] bg-risk-moderate/10 border border-risk-moderate/30 text-[12px] text-risk-moderate">
      <p className="font-semibold mb-1">Some clinical values were missing</p>
      <ul className="list-disc pl-5 space-y-0.5">
        {warnings.map((w) => (
          <li key={w.input}>{w.message}</li>
        ))}
      </ul>
    </div>
  )
}
