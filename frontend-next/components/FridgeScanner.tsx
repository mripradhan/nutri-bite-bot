'use client'

import React, { useCallback, useRef, useState } from 'react'
import { useApp } from '@/context/AppContext'
import { apiDetect } from '@/lib/api'
import type { DetectItem } from '@/types'

// The user's answer per detected item. Nothing is used until it has an answer (Revision 4, C4).
type Answer = { kind: 'confirm' } | { kind: 'choose'; name: string } | { kind: 'not_sure' } | { kind: 'remove' }

function candidatesOf(it: DetectItem): string[] {
  return Array.from(new Set([it.ingredient, ...it.alternatives].filter((x): x is string => !!x)))
}

export default function FridgeScanner() {
  const { addConfirmedDetections } = useApp()
  const [items, setItems] = useState<DetectItem[]>([])
  const [answers, setAnswers] = useState<Record<string, Answer>>({})
  const [isDragging, setIsDragging] = useState(false)
  const [imagePreview, setImagePreview] = useState<string | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const inputRef = useRef<HTMLInputElement>(null)

  const processFile = useCallback(
    async (file: File) => {
      if (!file.type.startsWith('image/')) {
        setError('Please upload an image file.')
        return
      }

      // Preview
      const reader = new FileReader()
      reader.onload = (e) => setImagePreview(e.target?.result as string)
      reader.readAsDataURL(file)

      setLoading(true)
      setError(null)
      setItems([])
      setAnswers({})

      try {
        const result = await apiDetect(file)
        setItems(result.items)
        // high-confidence, unambiguous items start ticked; the user can still change them
        const init: Record<string, Answer> = {}
        result.items.forEach((it) => {
          if (it.status === 'prefilled') init[it.detected_class] = { kind: 'confirm' }
        })
        setAnswers(init)
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Detection failed')
      } finally {
        setLoading(false)
      }
    },
    [],
  )

  const shown = items.filter((it) => it.status !== 'dropped')
  const dropped = items.filter((it) => it.status === 'dropped')
  const unanswered = shown.filter((it) => !answers[it.detected_class])

  const addConfirmed = () => {
    const entries: { name: string; candidates?: string[] }[] = []
    shown.forEach((it) => {
      const a = answers[it.detected_class]
      if (!a || a.kind === 'remove') return
      if (a.kind === 'choose') entries.push({ name: a.name })
      else if (a.kind === 'confirm' && it.ingredient) entries.push({ name: it.ingredient })
      else if (a.kind === 'not_sure') {
        const c = candidatesOf(it)
        if (c.length) entries.push({ name: c[0], candidates: c })
      }
    })
    addConfirmedDetections(entries)
  }

  const setAnswer = (cls: string, a: Answer) => setAnswers((prev) => ({ ...prev, [cls]: a }))

  const onDrop = useCallback(
    (e: React.DragEvent) => {
      e.preventDefault()
      setIsDragging(false)
      const file = e.dataTransfer.files[0]
      if (file) processFile(file)
    },
    [processFile],
  )

  const onFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0]
    if (file) processFile(file)
  }

  return (
    <section id="fridge-scanner" className="px-6 md:px-8 py-10">
      <div className="section-label mb-2">Computer Vision</div>
      <h2 className="text-[20px] font-bold text-text-primary mb-1">Fridge Scanner</h2>
      <p className="text-text-secondary text-[13px] mb-6">
        Upload a photo of your fridge or pantry. The detector suggests ingredients and maps
        them to the IFCT 2017 nutritional database.
      </p>
      <p className="text-[11px] text-risk-moderate mb-6">
        Every detected item must be confirmed, changed, marked &ldquo;not sure&rdquo; or removed before it is
        used. For &ldquo;not sure&rdquo;, the most restrictive limit among the possible foods is applied. Add
        missing items by name. Data notice: the uploaded image is sent to the Roboflow API for detection.
      </p>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
        {/* Drop zone */}
        <div
          onDragOver={(e) => { e.preventDefault(); setIsDragging(true) }}
          onDragLeave={() => setIsDragging(false)}
          onDrop={onDrop}
          onClick={() => inputRef.current?.click()}
          className={[
            'relative flex flex-col items-center justify-center rounded-[4px] border-2 border-dashed cursor-pointer transition-all duration-200 min-h-[240px] overflow-hidden',
            isDragging
              ? 'border-accent bg-accent/10 scale-[1.01]'
              : 'border-[#303236] bg-bg-card hover:border-accent/40 hover:bg-[#151617]',
          ].join(' ')}
        >
          <input
            ref={inputRef}
            type="file"
            accept="image/*"
            className="hidden"
            onChange={onFileChange}
          />

          {imagePreview ? (
            <div className="relative w-full h-full min-h-[240px]">
              {/* eslint-disable-next-line @next/next/no-img-element */}
              <img
                src={imagePreview}
                alt="Uploaded fridge scan"
                className="w-full h-full object-cover opacity-60 absolute inset-0"
              />
              <div className="absolute inset-0 flex items-center justify-center">
                <div className="bg-bg-primary/80 rounded-[4px] px-4 py-2 text-[12px] text-text-secondary backdrop-blur-sm">
                  Click to replace image
                </div>
              </div>
            </div>
          ) : (
            <div className="flex flex-col items-center gap-3 p-8 text-center">
              <div className="w-14 h-14 rounded-[4px] border border-[#303236] flex items-center justify-center bg-[#0d0d0d]">
                <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="#8a8f98" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round">
                  <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" />
                  <polyline points="17 8 12 3 7 8" />
                  <line x1="12" y1="3" x2="12" y2="15" />
                </svg>
              </div>
              <div>
                <p className="text-[13px] font-medium text-text-primary">
                  Drop an image here
                </p>
                <p className="text-[12px] text-text-muted mt-1">or click to browse</p>
              </div>
              <p className="text-[11px] text-text-muted">JPG, PNG, WEBP supported</p>
            </div>
          )}
        </div>

        {/* Results */}
        <div className="card flex flex-col gap-4">
          <div className="section-label">Detection Results</div>

          {loading && (
            <div className="flex-1 flex flex-col items-center justify-center gap-3 py-8">
              <svg className="animate-spin w-8 h-8 text-accent" viewBox="0 0 24 24" fill="none">
                <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" />
                <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4z" />
              </svg>
              <p className="text-[13px] text-text-secondary">Detecting ingredients…</p>
            </div>
          )}

          {error && !loading && (
            <div className="p-3 rounded-[4px] bg-risk-high/10 border border-risk-high/30 text-risk-high text-[13px]">
              {error}
            </div>
          )}

          {!loading && !error && items.length === 0 && (
            <div className="flex-1 flex items-center justify-center py-8">
              <p className="text-[13px] text-text-muted text-center">
                No ingredients detected yet.
                <br />
                Upload an image to begin.
              </p>
            </div>
          )}

          {!loading && items.length > 0 && (
            <>
              <ul className="flex flex-col gap-3">
                {shown.map((it) => {
                  const a = answers[it.detected_class]
                  const alts = candidatesOf(it).filter((c) => c !== it.ingredient)
                  return (
                    <li key={it.detected_class} className="rounded-[4px] border border-[#303236] p-3">
                      <div className="flex items-baseline justify-between gap-2">
                        <span className="text-[13px] font-medium text-text-primary">
                          {it.ingredient ?? it.detected_class}
                        </span>
                        <span className="text-[11px] text-text-muted">
                          {Math.round(it.confidence * 100)}% confidence
                        </span>
                      </div>
                      {(it.reason || it.message) && (
                        <p className="text-[11px] text-risk-moderate mt-1">{it.message ?? `Please confirm: ${it.reason}`}</p>
                      )}
                      <div className="flex flex-wrap gap-2 mt-2">
                        {it.status !== 'unsupported' && (
                          <button
                            onClick={() => setAnswer(it.detected_class, { kind: 'confirm' })}
                            className={`chip text-[11px] ${a?.kind === 'confirm' ? 'chip-accent' : ''}`}
                          >
                            Yes, {it.ingredient}
                          </button>
                        )}
                        {alts.map((alt) => (
                          <button
                            key={alt}
                            onClick={() => setAnswer(it.detected_class, { kind: 'choose', name: alt })}
                            className={`chip text-[11px] ${a?.kind === 'choose' && a.name === alt ? 'chip-accent' : ''}`}
                          >
                            {alt}
                          </button>
                        ))}
                        {candidatesOf(it).length > 1 && (
                          <button
                            onClick={() => setAnswer(it.detected_class, { kind: 'not_sure' })}
                            className={`chip text-[11px] ${a?.kind === 'not_sure' ? 'chip-accent' : ''}`}
                          >
                            Not sure
                          </button>
                        )}
                        <button
                          onClick={() => setAnswer(it.detected_class, { kind: 'remove' })}
                          className={`chip text-[11px] ${a?.kind === 'remove' ? 'chip-accent' : ''}`}
                        >
                          Not present
                        </button>
                      </div>
                    </li>
                  )
                })}
              </ul>

              {dropped.length > 0 && (
                <p className="text-[11px] text-text-muted">
                  Not recognised with enough confidence: {dropped.map((d) => d.detected_class).join(', ')}. Add them
                  by name if present.
                </p>
              )}

              <button
                onClick={addConfirmed}
                disabled={unanswered.length > 0}
                className="mt-auto py-2.5 px-4 rounded-full bg-accent text-[#000000] text-[13px] font-semibold hover:bg-accent-hover transition-colors disabled:opacity-40 disabled:cursor-not-allowed"
              >
                {unanswered.length > 0
                  ? `Answer ${unanswered.length} more item${unanswered.length !== 1 ? 's' : ''} to continue`
                  : 'Add confirmed items to Portion Analysis'}
              </button>
            </>
          )}
        </div>
      </div>
    </section>
  )
}
