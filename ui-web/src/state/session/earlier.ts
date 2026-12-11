/* "Load earlier messages": session.resume serves only the last N rows
   (sessions.resume_tail). This remembers how many rows the page holds and
   whether older ones exist, and fetches older pages on demand in the
   background. Refused while a turn is live: the repaint would drop the
   streaming row. */
import { current } from '../../lib/session'
import { gateway } from '../../rpc/gateway'
import { makeStore } from '../store'

import type { ResultOf, TranscriptMessage } from '../../rpc/generated'

const PAGE = 100

interface Held {
  id: string
  count: number
  has: boolean
  busy: boolean
  failed?: boolean
  mismatch?: boolean
  oldest?: number
}

/* Only idle parked sessions share this budget. Active scrollback and genuinely
   streaming conversations never compete with it. */
export const PARKED_ROW_BUDGET = 600
const PARKED_MAX_CHATS = 4
export const TAIL = 50

export interface Entry {
  rows: TranscriptMessage[]
  has: boolean
  oldest?: number
  count: number
}

const cache = new Map<string, Entry>()
const recency = new Map<string, number>()
let accessSeq = 0
const evictListeners = new Set<(id: string, full: boolean, droppedRows: TranscriptMessage[], keptRows: TranscriptMessage[]) => void>()
const extraWeightProviders = new Set<(id: string) => number>()
const parkedIdsProviders = new Set<() => Iterable<string>>()
const evictionGuards = new Set<(id: string) => boolean>()

export const cached = (id: string): Entry | undefined => cache.get(id)

export const onEvict = (fn: (id: string, full: boolean, droppedRows: TranscriptMessage[], keptRows: TranscriptMessage[]) => void): (() => void) => {
  evictListeners.add(fn)
  return () => { evictListeners.delete(fn) }
}

export function clearCursor(id: string): void {
  const e = cache.get(id)
  if (!e) return
  cache.set(id, { rows: [], has: true, count: 0 })
}

export const registerWeight = (fn: (id: string) => number): (() => void) => {
  extraWeightProviders.add(fn)
  return () => { extraWeightProviders.delete(fn) }
}

export const registerParkedIds = (fn: () => Iterable<string>): (() => void) => {
  parkedIdsProviders.add(fn)
  return () => { parkedIdsProviders.delete(fn) }
}

export const registerEvictionGuard = (fn: (id: string) => boolean): (() => void) => {
  evictionGuards.add(fn)
  return () => { evictionGuards.delete(fn) }
}

function extraWeight(id: string): number {
  let w = 0
  extraWeightProviders.forEach((fn) => { w += Math.max(0, fn(id)) })
  return w
}

function entryWeight(id: string, e?: Entry): number {
  return Math.max(e?.rows.length ?? 0, extraWeight(id))
}

function allTrackedIds(): string[] {
  const seen = new Set<string>()
  for (const id of cache.keys()) seen.add(id)
  parkedIdsProviders.forEach((fn) => {
    for (const id of fn()) if (id) seen.add(id)
  })
  return [...seen].sort((a, b) => (recency.get(a) ?? 0) - (recency.get(b) ?? 0))
}

function markRecent(id: string): void {
  if (!id) return
  accessSeq += 1
  recency.set(id, accessSeq)
}

function isProtected(id: string): boolean {
  return [...evictionGuards].some((fn) => fn(id))
}

export function evict(active: string): void {
  const ids = allTrackedIds().filter((id) => id !== active && !isProtected(id))
  let total = ids.reduce((n, id) => n + entryWeight(id, cache.get(id)), 0)
  let hosts = ids.filter((id) => extraWeight(id) > 0).length
  for (const id of ids) {
    if (total <= PARKED_ROW_BUDGET && hosts <= PARKED_MAX_CHATS) return
    const e = cache.get(id)
    const rowLen = e ? e.rows.length : 0
    const extra = extraWeight(id)
    if (rowLen > TAIL || extra > TAIL) {
      const before = entryWeight(id, e)
      let droppedRows: TranscriptMessage[] = []
      let keptRows: TranscriptMessage[] = []
      if (e) {
        const nextRows = rowLen > TAIL ? e.rows.slice(-TAIL) : e.rows
        const droppedCount = rowLen - nextRows.length
        if (droppedCount > 0) droppedRows = e.rows.slice(0, droppedCount)
        keptRows = nextRows
        const nextOldest = e.oldest !== undefined ? e.oldest + e.count - nextRows.length : undefined
        cache.set(id, {
          rows: nextRows, has: e.has || droppedCount > 0 || extra > TAIL, oldest: nextOldest,
          count: nextRows.length,
        })
      } else if (extra > TAIL) {
        cache.set(id, { rows: [], has: true, count: 0 })
      }
      evictListeners.forEach((fn) => fn(id, false, droppedRows, keptRows))
      total -= Math.max(0, before - entryWeight(id, cache.get(id)))
    }
    if (total <= PARKED_ROW_BUDGET && hosts <= PARKED_MAX_CHATS) return
    const retained = cache.get(id)
    const retainedExtra = extraWeight(id)
    const before = entryWeight(id, retained)
    if (before <= 0) continue
    const droppedRows = retained ? retained.rows : []
    cache.set(id, { rows: [], has: !!(retained?.has || droppedRows.length || retainedExtra), count: 0 })
    evictListeners.forEach((fn) => fn(id, true, droppedRows, []))
    if (retainedExtra > 0 && extraWeight(id) === 0) hosts -= 1
    total -= Math.max(0, before - entryWeight(id, cache.get(id)))
  }
}

function remember(id: string, rows: TranscriptMessage[], has: boolean, oldest?: number, count = rows.length): void {
  if (!id) return
  cache.delete(id)
  cache.set(id, { rows: oldest !== undefined ? rows.slice(-TAIL) : rows, has, oldest, count })
  markRecent(id)
  evict(id)
}

export function leave(id: string): void {
  const e = cache.get(id)
  if (!e) return
  const rows = e.rows.slice(-TAIL)
  cache.set(id, {
    rows, count: rows.length, has: e.has || e.count > rows.length,
    oldest: e.oldest !== undefined ? e.oldest + e.count - rows.length : undefined,
  })
}

/** Source-row prefix removed from the normalized lane on return to bottom. */
export function compactHistory(dropped: number): void {
  const held = get()
  if (dropped <= 0 || held.oldest === undefined || held.busy) return
  const h = { ...held, count: Math.max(0, held.count - dropped), oldest: held.oldest + dropped, has: true }
  const e = cache.get(h.id)
  if (e) remember(h.id, e.rows, h.has, h.oldest, h.count)
  set(h)
}

export function touch(id: string): void {
  if (!id) return
  markRecent(id)
  const existing = cache.get(id)
  if (existing) {
    cache.delete(id)
    cache.set(id, existing)
  }
  evict(id)
}

export function reconcile(
  id: string,
  freshRows: TranscriptMessage[],
  hasMore: boolean,
  oldestIndex?: number,
  totalMessages?: number,
): { rows: TranscriptMessage[]; has: boolean; oldest?: number } {
  const prev = cache.get(id)
  if (
    prev &&
    prev.rows.length > 0 &&
    prev.count === prev.rows.length &&
    prev.oldest !== undefined &&
    oldestIndex !== undefined &&
    prev.oldest < oldestIndex &&
    prev.oldest + prev.rows.length >= oldestIndex
  ) {
    const prefixLen = oldestIndex - prev.oldest
    const merged = [...prev.rows.slice(0, prefixLen), ...freshRows]
    const mergedHas = prev.oldest > 0 || (totalMessages !== undefined && prev.oldest > 0)
    return { rows: merged, has: prev.has && mergedHas, oldest: prev.oldest }
  }
  return { rows: freshRows, has: hasMore, oldest: oldestIndex }
}

const INITIAL_HELD: Held = { id: '', count: 0, has: false, busy: false }
const store = makeStore<Held>(INITIAL_HELD)
export const { get, set, subscribe } = store
let generation = 0
let demanded = false
const inFlight = new Map<string, Promise<ResultOf<'session.resume'>>>()

interface HistoryView {
  busy(): boolean
  version(): string
  render(rows: TranscriptMessage[], preserve?: boolean): boolean | void
  prepend(rows: TranscriptMessage[], commit: () => void): void
  preserveAnchor(update: () => void): void
}

let historyView: HistoryView | undefined
export function connectHistoryView(next: HistoryView): void { historyView = next }
export function resumeEarlierDemand(): void { if (demanded) void requestEarlier() }

export const snapshot = (): Held => get()
export const currentGeneration = (): number => generation

export function cancel(id: string, expectedGen?: number): void {
  const held = get()
  if (held.id !== id) return
  if (expectedGen !== undefined && expectedGen !== generation) return
  generation += 1
  demanded = false
  set({ ...held, busy: false })
}

export function _resetForTests(): void {
  store._resetForTests()
  generation += 1
  demanded = false
  cache.clear()
  recency.clear()
  accessSeq = 0
  inFlight.clear()
}

export function note(
  id: string,
  count: number,
  has: boolean,
  rows: TranscriptMessage[] = [],
  oldest?: number,
): void {
  generation += 1
  demanded = false
  if (rows.length) remember(id, rows, has, oldest, count)
  else if (id && count === 0 && !has) {
    cache.delete(id)
    markRecent(id)
    evict(id)
  } else if (id && (has || oldest !== undefined)) {
    const prev = cache.get(id)
    remember(id, prev?.rows || [], has, oldest ?? prev?.oldest, count)
  } else if (id) {
    markRecent(id)
    evict(id)
  }
  set({ id, count, has, busy: false, oldest: oldest ?? cache.get(id)?.oldest })
}

export const requestEarlier = (): Promise<void> => loadEarlier()

export function retryEarlier(): Promise<void> {
  set({ ...get(), failed: false })
  return requestEarlier()
}

export async function reloadHistory(): Promise<void> {
  const h = get()
  const gen = generation
  const view = historyView
  if (!view || !h.id || current() !== h.id || h.busy || view.busy()) return
  set({ ...h, busy: true })
  const version = view.version()
  try {
    const r = await gateway().call('session.resume', { session_id: h.id })
    if (gen !== generation || current() !== h.id) return
    if (view.busy() || version !== view.version()) { set({ ...h, busy: false }); return }
    if (view.render(r.messages) === false) { set({ ...h, busy: false, mismatch: true }); return }
    note(h.id, r.messages.length, !!r.has_more, r.messages, r.oldest_index)
  } catch {
    if (gen !== generation || current() !== h.id) return
    if (view.busy() || version !== view.version()) { set({ ...h, busy: false }); return }
    set({ ...h, busy: false, failed: true })
  }
}

export async function loadEarlier(): Promise<void> {
  const h = get()
  const gen = generation
  const view = historyView
  if (!view || !h.id || current() !== h.id || !h.has || h.busy || h.failed || h.mismatch) return
  demanded = true
  if (view.busy()) return
  demanded = false
  set({ ...h, busy: true })
  const version = view.version()
  const useCursor = h.oldest !== undefined && h.oldest > 0
  // Cursorless replay must cover the entire existing suffix.
  const reqParams = useCursor
    ? { session_id: h.id, before: h.oldest!, limit: PAGE }
    : { session_id: h.id, before: 1e9, limit: h.count + PAGE }
  const key = `${h.id}:${reqParams.before}:${reqParams.limit}`
  try {
    let req = inFlight.get(key)
    if (!req) {
      req = gateway().call('session.resume', reqParams)
      inFlight.set(key, req)
      const cleanup = (): void => { if (inFlight.get(key) === req) inFlight.delete(key) }
      req.then(cleanup, cleanup)
    }
    const r = await req
    if (gen !== generation || current() !== h.id) return
    if (view.busy() || view.version() !== version) {
      set({ ...h, busy: false })
      demanded = true
      return
    }
    const incoming = r.messages || []
    const existingRows = cache.get(h.id)?.rows || []
    const rows = useCursor ? [...incoming, ...existingRows] : incoming
    const added = useCursor ? incoming.length : rows.length - h.count
    const nextOldest = typeof r.oldest_index === 'number'
      ? r.oldest_index
      : (h.oldest !== undefined ? Math.max(0, h.oldest - Math.max(0, added)) : undefined)
    if (useCursor && r.total_messages !== undefined && r.total_messages < h.oldest! + h.count) {
      console.warn('session.resume: stored history shrank below mounted suffix', h.id, h.oldest, r.total_messages)
      set({ ...h, busy: false, mismatch: true })
      await reloadHistory()
      return
    }
    if (!useCursor && incoming.length === 0 && !r.has_more) {
      set({ ...h, has: false, busy: false })
      return
    }
    if (
      added <= 0 ||
      (useCursor && (r.oldest_index === undefined || r.oldest_index < 0 || r.oldest_index + incoming.length !== h.oldest!))
    ) {
      console.warn('session.resume: history cursor misaligned', h.id, h.oldest, nextOldest, incoming.length)
      set({ ...h, busy: false, mismatch: true })
      return
    }
    const commitState = (): void => {
      const count = h.count + added
      remember(h.id, rows, !!r.has_more, nextOldest, count)
      set({
        id: h.id,
        count,
        has: !!r.has_more,
        busy: false,
        oldest: nextOldest,
      })
    }
    view.preserveAnchor(() => {
      if (useCursor) view.prepend(incoming, commitState)
      else if (view.render(rows, true) !== false) commitState()
      else {
        console.warn('session.resume: history replay did not cover the mounted suffix', h.id)
        set({ ...h, busy: false, mismatch: true })
      }
    })
  } catch {
    if (gen !== generation || current() !== h.id) return
    if (view.busy() || view.version() !== version) {
      set({ ...h, busy: false })
      demanded = true
      return
    }
    set({ ...h, busy: false, failed: true })
  }
}
