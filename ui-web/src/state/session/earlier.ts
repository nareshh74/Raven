/* "Load earlier messages": session.resume serves only the last N rows
   (sessions.resume_tail). This remembers how many rows the page holds and
   whether older ones exist, and fetches older pages on demand in the
   background. Refused while a turn is live: the repaint would drop the
   streaming row. */
import { turn } from '../../features/composer/mount'
import { historyVersion, prependHistory, renderHistory } from '../../features/transcript/source'
import { current } from '../../lib/session'
import { gateway } from '../../rpc/gateway'

import type { ResultOf, TranscriptMessage } from '../../rpc/generated'

const PAGE = 100
export const LOOKAHEAD = 2

interface Held {
  id: string
  count: number
  has: boolean
  busy: boolean
  failed?: boolean
  paused?: boolean
  oldest?: number
}

/* Per-conversation cache of the rows last read, least recently viewed first.
   Over BUDGET total memory units (cached rows + parked rendered segments,
   including draft-started parked conversations), the oldest rows/segments of
   the least recently viewed non-active conversation go first down to its TAIL;
   reload metadata (`has`) survives even if cached rows are dropped completely
   so a revisit reloads from the tail and prefetches earlier batches cleanly.
   The active conversation is never evicted. */
export const BUDGET = 1000
export const TAIL = 50

export interface Entry {
  rows: TranscriptMessage[]
  has: boolean
  oldest?: number
  earlierRows?: number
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
  cache.set(id, { rows: [], has: true })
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
  return (e ? e.rows.length : 0) + extraWeight(id)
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

function prefetchHeadroom(active: string, activeRows: number): number {
  let protectedWeight = 0
  for (const id of allTrackedIds()) {
    if (id !== active && isProtected(id)) protectedWeight += entryWeight(id, cache.get(id))
  }
  return Math.max(0, BUDGET - activeRows - protectedWeight)
}

export function evict(active: string): void {
  const ids = allTrackedIds()
  let total = 0
  for (const id of ids) total += entryWeight(id, cache.get(id))
  for (const id of ids) {
    if (total <= BUDGET) return
    if (id === active || isProtected(id)) continue
    const e = cache.get(id)
    const rowLen = e ? e.rows.length : 0
    const extra = extraWeight(id)
    if (rowLen > TAIL || extra > TAIL) {
      const before = rowLen + extra
      let droppedRows: TranscriptMessage[] = []
      let keptRows: TranscriptMessage[] = []
      if (e) {
        const nextRows = rowLen > TAIL ? e.rows.slice(-TAIL) : e.rows
        const droppedCount = rowLen - nextRows.length
        if (droppedCount > 0) droppedRows = e.rows.slice(0, droppedCount)
        keptRows = nextRows
        const nextOldest = e.oldest !== undefined ? e.oldest + droppedCount : undefined
        cache.set(id, {
          rows: nextRows, has: e.has || droppedCount > 0 || extra > TAIL, oldest: nextOldest,
          earlierRows: Math.max(0, (e.earlierRows ?? 0) - droppedCount),
        })
      } else if (extra > TAIL) {
        cache.set(id, { rows: [], has: true })
      }
      evictListeners.forEach((fn) => fn(id, false, droppedRows, keptRows))
      total -= Math.max(0, before - entryWeight(id, cache.get(id)))
    }
    if (total <= BUDGET) return
    const retained = cache.get(id)
    const retainedExtra = extraWeight(id)
    const before = entryWeight(id, retained)
    if (before <= 0) continue
    const droppedRows = retained ? retained.rows : []
    cache.set(id, { rows: [], has: !!(retained?.has || droppedRows.length || retainedExtra) })
    evictListeners.forEach((fn) => fn(id, true, droppedRows, []))
    total -= Math.max(0, before - entryWeight(id, cache.get(id)))
  }
}

function remember(id: string, rows: TranscriptMessage[], has: boolean, oldest?: number, earlierRows = 0): void {
  if (!id) return
  cache.delete(id)
  cache.set(id, { rows, has, oldest, earlierRows })
  markRecent(id)
  evict(id)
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

let held: Held = { id: '', count: 0, has: false, busy: false }
let generation = 0
let above: number | undefined
let prefetchedRows = 0
let minRows = 0
let timer: ReturnType<typeof setTimeout> | undefined
const inFlight = new Map<string, Promise<ResultOf<'session.resume'>>>()
const subs = new Set<() => void>()
const set = (h: Held): void => { held = h; subs.forEach((f) => f()) }

let turnSubscribed = false
function ensureTurnSubscription(): void {
  if (turnSubscribed) return
  if (typeof turn?.onIdle === 'function') {
    turnSubscribed = true
    turn.onIdle(() => {
      if (held.id && held.has) schedulePrefetch()
    })
  }
}

export const subscribe = (f: () => void): (() => void) => { subs.add(f); return () => { subs.delete(f) } }
export const snapshot = (): Held => held
export const currentGeneration = (): number => generation

export function cancel(id: string, expectedGen?: number): void {
  if (held.id !== id) return
  if (expectedGen !== undefined && expectedGen !== generation) return
  generation += 1
  if (timer !== undefined) clearTimeout(timer)
  timer = undefined
  set({ ...held, busy: false })
}

export function _resetForTests(): void {
  note('', 0, false)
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
  eagerBatches = 0,
  retainedEarlierRows = 0,
): void {
  generation += 1
  if (timer !== undefined) clearTimeout(timer)
  timer = undefined
  above = undefined
  prefetchedRows = Math.max(0, retainedEarlierRows)
  minRows = Math.max(0, eagerBatches) * PAGE
  if (rows.length) remember(id, rows, has, oldest, prefetchedRows)
  else if (id && count === 0 && !has) {
    cache.delete(id)
    markRecent(id)
    evict(id)
  } else if (id && (has || oldest !== undefined)) {
    const prev = cache.get(id)
    const nextOldest = rows.length ? oldest : undefined
    remember(id, prev?.rows || [], has, prev?.rows.length ? (oldest ?? prev.oldest) : nextOldest, prefetchedRows)
  } else if (id) {
    markRecent(id)
    evict(id)
  }
  const effectiveOldest = rows.length ? oldest : (cache.get(id)?.rows.length ? (oldest ?? cache.get(id)?.oldest) : undefined)
  set({ id, count, has, busy: false, paused: prefetchHeadroom(id, count) <= 0, oldest: effectiveOldest })
  ensureTurnSubscription()
  schedulePrefetch()
}

/** Report the visible turn's source-row offset, independent of row heights. */
export function viewed(id: string, offset: number): void {
  if (held.id !== id) return
  above = Math.max(0, offset)
  schedulePrefetch()
}

export function needsPrefetch(): boolean {
  const h = held
  if (!h.id || current() !== h.id || !h.has || h.busy || h.failed || h.paused || turn.busy()) return false
  if (prefetchHeadroom(h.id, h.count) <= 0) return false
  if (prefetchedRows < minRows) return true
  const before = above ?? Math.max(0, h.count - 1)
  return before < LOOKAHEAD * PAGE
}

function pickAnchor(scroller: HTMLElement | null): {
  el?: Element
  segAttr?: { attr: string; val: string }
  top?: number
} {
  if (!scroller || typeof scroller.getBoundingClientRect !== 'function' || typeof scroller.querySelectorAll !== 'function') {
    return {}
  }
  const scrollerTop = scroller.getBoundingClientRect().top
  const segSelector = '#stage [data-seg-id], #stage [data-ask], #stage [data-delivered], #stage [data-answer]'
  for (const el of scroller.querySelectorAll(segSelector)) {
    const rect = el.getBoundingClientRect()
    if (rect.bottom > scrollerTop) {
      const htmlEl = el as HTMLElement
      const segAttr = htmlEl.dataset?.segId ? { attr: 'data-seg-id', val: htmlEl.dataset.segId }
        : htmlEl.dataset?.ask ? { attr: 'data-ask', val: htmlEl.dataset.ask }
        : htmlEl.dataset?.delivered ? { attr: 'data-delivered', val: htmlEl.dataset.delivered }
        : htmlEl.dataset?.answer ? { attr: 'data-answer', val: htmlEl.dataset.answer }
        : undefined
      return { el, segAttr, top: rect.top }
    }
  }
  for (const el of scroller.querySelectorAll('#stage .turn')) {
    const rect = el.getBoundingClientRect()
    if (rect.bottom > scrollerTop) return { el, top: rect.top }
  }
  return {}
}

export async function loadEarlier(auto = false): Promise<void> {
  const h = held
  const gen = generation
  if (!h.id || current() !== h.id || !h.has || h.busy || turn.busy() || (auto && (h.failed || h.paused))) return
  const nearTop = (above ?? Math.max(0, h.count - 1)) < LOOKAHEAD * PAGE
  const deficit = Math.max(0, minRows - prefetchedRows)
  const pageSize = auto
    ? Math.min(PAGE, prefetchHeadroom(h.id, h.count), nearTop ? PAGE : deficit)
    : PAGE
  if (pageSize <= 0) {
    set({ ...h, paused: true })
    return
  }
  set({ ...h, busy: true })
  const version = historyVersion()
  const scroller = document.getElementById('scroll')
  const cachedEntry = cache.get(h.id)
  const useCursor = h.oldest !== undefined && h.oldest > 0 && (cachedEntry?.rows.length ?? 0) > 0 && cachedEntry!.rows.length === h.count
  // Cursorless replay requests the total tail window (h.count + capped pageSize)
  // to retain existing rows while adding at most pageSize; cursor limits count only new rows.
  const reqParams = useCursor
    ? { session_id: h.id, before: h.oldest!, limit: pageSize }
    : { session_id: h.id, before: 1e9, limit: h.count + pageSize }
  const key = `${h.id}:${reqParams.before}:${reqParams.limit}`
  let req = inFlight.get(key)
  if (!req) {
    req = gateway().call('session.resume', reqParams)
    inFlight.set(key, req)
    const cleanup = (): void => { if (inFlight.get(key) === req) inFlight.delete(key) }
    req.then(cleanup, cleanup)
  }
  try {
    const r = await req
    if (gen !== generation || current() !== h.id) return
    if (turn.busy() || historyVersion() !== version) {
      set({ ...h, busy: false })
      if (!turn.busy()) schedulePrefetch()
      return
    }
    const height = scroller?.scrollHeight || 0
    const top = scroller?.scrollTop || 0
    const anchor = pickAnchor(scroller)
    const incoming = r.messages || []
    const existingRows = cache.get(h.id)?.rows || []
    const rows = useCursor ? [...incoming, ...existingRows] : incoming
    const added = rows.length - h.count
    const nextOldest = typeof r.oldest_index === 'number'
      ? r.oldest_index
      : (h.oldest !== undefined ? Math.max(0, h.oldest - Math.max(0, added)) : undefined)
    const commitState = (): void => {
      if (above !== undefined) above += Math.max(0, added)
      if (added > 0) prefetchedRows += added
      remember(h.id, rows, !!r.has_more, nextOldest, prefetchedRows)
      set({
        id: h.id,
        count: rows.length,
        has: !!r.has_more,
        busy: false,
        paused: prefetchHeadroom(h.id, rows.length) <= 0 || (added <= 0 && !!r.has_more),
        oldest: nextOldest,
      })
    }
    if (useCursor && typeof prependHistory === 'function') {
      prependHistory(incoming, commitState)
    } else {
      const accepted = renderHistory(rows, true) !== false
      if (!accepted) {
        // Lane rejected the tail replay (existing lane holds uncovered live/earlier content):
        // do NOT commit a mismatched cache or cursor that disagrees with the lane.
        set({ ...h, busy: false, paused: true })
        return
      }
      commitState()
    }
    if (scroller) {
      let shift = scroller.scrollHeight - height
      if (anchor.top !== undefined) {
        const target = anchor.el?.isConnected
          ? anchor.el
          : (anchor.segAttr ? scroller.querySelector(`#stage [${anchor.segAttr.attr}="${anchor.segAttr.val}"]`) : null)
        if (target) shift = target.getBoundingClientRect().top - anchor.top
      }
      if (shift) {
        const nextTop = Math.max(0, top + shift)
        scroller.scrollTo?.({ top: nextTop, behavior: 'instant' })
        if (!scroller.scrollTo) scroller.scrollTop = nextTop
      }
    }
    schedulePrefetch()
  } catch {
    if (gen === generation && current() === h.id) set({ ...h, busy: false, failed: true })
  }
}

export function schedulePrefetch(): void {
  ensureTurnSubscription()
  if (!held.id || !held.has) return
  if (turn.busy()) return
  if (timer !== undefined) return
  timer = setTimeout(() => {
    timer = undefined
    if (needsPrefetch()) void loadEarlier(true)
  }, 150)
}
