/* Demand-driven history, cursor progress, and parked residency contracts. */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const { call, render, prepend, state, idle } = vi.hoisted(() => ({
  call: vi.fn(), render: vi.fn(), prepend: vi.fn(),
  state: { busy: false, id: 's1', version: '' }, idle: new Set<() => void>(),
}))
vi.mock('../../rpc/gateway', () => ({ gateway: () => ({ call }) }))
vi.mock('../../lib/session', () => ({ current: () => state.id }))

import type { SessionResumeResult, TranscriptMessage } from '../../rpc/generated'

import { _resetForTests, cached, cancel, connectHistoryView, currentGeneration, evict, loadEarlier, note, onEvict, reconcile, registerEvictionGuard, registerParkedIds, registerWeight, requestEarlier, resumeEarlierDemand, retryEarlier, snapshot, TAIL, touch } from './earlier'

connectHistoryView({ busy: () => state.busy, version: () => state.version, render,
  prepend: (rows, commit) => { prepend(rows); commit() }, preserveAnchor: (update) => update() })
idle.add(resumeEarlierDemand)

const rows = (n: number, from = 0): TranscriptMessage[] => Array.from({ length: n }, (_, i) => ({ role: 'user', text: `row ${from + i}` }))
const page = (n = 100, oldest = 850, has = true): SessionResumeResult => ({
  session_id: 's1',
  info: { model: '', model_id: '', provider: '', context_window: 0, lazy: true, skills: {}, tools: {}, usage: { input: 0, output: 0, cost_usd: 0, calls: 0, context_max: 0, context_used: 0, context_percent: 0 }, version: '', cwd: '', mcp_servers: [] },
  messages: rows(n, oldest), oldest_index: oldest, has_more: has, total_messages: 1000,
})
beforeEach(() => {
  _resetForTests(); vi.useFakeTimers(); state.id = 's1'; state.busy = false; state.version = ''
  call.mockReset(); render.mockReset(); prepend.mockReset()
  note('s1', 50, true, rows(50, 950), 950)
})
afterEach(() => { _resetForTests(); vi.useRealTimers() })

describe('demand-driven history', () => {
  it('does not fetch on open or idle timers', async () => {
    await vi.advanceTimersByTimeAsync(5000)
    expect(call).not.toHaveBeenCalled()
  })
  it('fetches one cursor page, deduplicates demand, and never drains on commit', async () => {
    let done!: (r: SessionResumeResult) => void
    call.mockReturnValue(new Promise<SessionResumeResult>((resolve) => { done = resolve }))
    const a = requestEarlier(); const b = requestEarlier()
    expect(call).toHaveBeenCalledTimes(1)
    expect(call).toHaveBeenCalledWith('session.resume', { session_id: 's1', before: 950, limit: 100 })
    done(page()); await Promise.all([a, b])
    await vi.advanceTimersByTimeAsync(5000)
    expect(call).toHaveBeenCalledTimes(1)
    expect(snapshot()).toMatchObject({ count: 150, oldest: 850, has: true, busy: false })
    expect(prepend).toHaveBeenCalledWith(rows(100, 850))
    expect(cached('s1')!.rows).toHaveLength(TAIL)
    call.mockResolvedValue(page(100, 750))
    await requestEarlier()
    expect(call.mock.calls[1]![1].before).toBe(850)
    expect(snapshot().count).toBe(250)
  })
  it('defers demand until turn idle and cancels deferred demand on leave', async () => {
    state.busy = true; await requestEarlier()
    expect(call).not.toHaveBeenCalled()
    call.mockResolvedValue(page()); state.busy = false
    idle.forEach((fn) => fn()); await vi.advanceTimersByTimeAsync(0)
    expect(call).toHaveBeenCalledTimes(1)
    state.busy = true; await requestEarlier(); cancel('s1')
    state.busy = false; idle.forEach((fn) => fn())
    expect(call).toHaveBeenCalledTimes(1)
  })
  it('requires explicit retry after RPC failure', async () => {
    call.mockRejectedValue(new Error('offline')); await requestEarlier()
    expect(snapshot()).toMatchObject({ failed: true, has: true, oldest: 950 })
    await requestEarlier(); expect(call).toHaveBeenCalledTimes(1)
    call.mockResolvedValue(page()); await retryEarlier()
    expect(snapshot()).toMatchObject({ busy: false, count: 150 })
    expect(snapshot().failed).toBeFalsy()
  })
  it.each([page(0, 950), page(100, 950), page(100, 960)])('stops a non-progressing cursor without false exhaustion', async (r) => {
    call.mockResolvedValue(r); await requestEarlier(); await requestEarlier()
    expect(call).toHaveBeenCalledTimes(1)
    expect(snapshot()).toMatchObject({ mismatch: true, has: true, oldest: 950, count: 50 })
    expect(prepend).not.toHaveBeenCalled()
  })
  it('rejects an empty terminal page that does not reach the cursor', async () => {
    call.mockResolvedValue(page(0, 0, false)); await requestEarlier()
    expect(snapshot()).toMatchObject({ has: true, count: 50, busy: false, mismatch: true })
  })
  it('rejects cursorless replay without mutating its cache', async () => {
    note('s1', 50, true, rows(50)); render.mockReturnValue(false)
    call.mockResolvedValue(page(150, 850)); await requestEarlier()
    expect(snapshot()).toMatchObject({ mismatch: true, count: 50, has: true })
    expect(cached('s1')!.rows).toHaveLength(50)
  })
  it('ignores a stale result after cancellation or session switch', async () => {
    let done!: (r: SessionResumeResult) => void
    call.mockReturnValue(new Promise<SessionResumeResult>((resolve) => { done = resolve }))
    const pending = loadEarlier(); const gen = currentGeneration()
    cancel('s1', gen); note('s2', 0, false)
    done(page()); await pending
    expect(prepend).not.toHaveBeenCalled()
    expect(snapshot()).toMatchObject({ id: 's2', count: 0 })
  })
  it('rejects misaligned cursor pages when storage shrinks and refreshes suffix cleanly', async () => {
    const refreshed = page(50, 450, true)
    refreshed.total_messages = 500
    // Server clamped `before=950` down to stored total 500 -> returned rows 400..500, which do not join 950.
    const clamped: SessionResumeResult = { ...page(100, 400, true), total_messages: 500 }
    call.mockResolvedValueOnce(clamped).mockResolvedValueOnce(refreshed)
    await requestEarlier()
    await vi.advanceTimersByTimeAsync(0)
    expect(prepend).not.toHaveBeenCalled()
    expect(call).toHaveBeenNthCalledWith(2, 'session.resume', { session_id: 's1' })
    expect(render).toHaveBeenCalledWith(refreshed.messages)
    expect(snapshot()).toMatchObject({ count: 50, oldest: 450, has: true, busy: false })
    expect(snapshot().mismatch).toBeFalsy()
  })
  it('rejects a cursor page whose oldest_index + messages.length does not meet held.oldest', async () => {
    call.mockResolvedValue(page(50, 850, true))
    await requestEarlier()
    expect(prepend).not.toHaveBeenCalled()
    expect(snapshot()).toMatchObject({ mismatch: true, has: true, oldest: 950, count: 50 })
  })
  it('ignores stale failures after history version changes or turn becomes busy', async () => {
    let fail!: (err: Error) => void
    call.mockReturnValue(new Promise<SessionResumeResult>((_resolve, reject) => { fail = reject }))
    const pending = requestEarlier()
    state.version = 'mutated'
    fail(new Error('stale-net-err'))
    await pending
    expect(snapshot().failed).toBeFalsy()
    expect(snapshot().busy).toBe(false)

    call.mockReturnValue(new Promise<SessionResumeResult>((_resolve, reject) => { fail = reject }))
    const pending2 = requestEarlier()
    state.busy = true
    fail(new Error('busy-net-err'))
    await pending2
    expect(snapshot().failed).toBeFalsy()
    expect(snapshot().busy).toBe(false)
  })
  it('discards pages that race a history mutation, then resumes deferred demand on idle', async () => {
    let done!: (r: SessionResumeResult) => void
    call.mockReturnValue(new Promise<SessionResumeResult>((resolve) => { done = resolve }))
    const pending = requestEarlier(); state.version = 'changed'; done(page()); await pending
    expect(prepend).not.toHaveBeenCalled()
    expect(snapshot().busy).toBe(false)
    call.mockResolvedValue(page()); idle.forEach((fn) => fn()); await vi.advanceTimersByTimeAsync(0)
    expect(snapshot().count).toBe(150)
  })
})

describe('parked-only LRU', () => {
  it('never blocks active history even with protected parked weight', async () => {
    const off = registerWeight((id) => id === 'parked' ? 10000 : 0)
    const guard = registerEvictionGuard((id) => id === 'parked')
    const ids = registerParkedIds(() => ['parked'])
    try { call.mockResolvedValue(page()); await requestEarlier(); expect(snapshot().count).toBe(150) }
    finally { off(); guard(); ids() }
  })
  it('single-counts raw and rendered rows and evicts least recently viewed idle hosts past four', () => {
    const weights = new Map<string, number>()
    const removed: string[] = []
    const off = registerWeight((id) => weights.get(id) ?? 0)
    const ids = registerParkedIds(() => weights.keys())
    const listener = onEvict((id, full) => { if (full) { removed.push(id); weights.delete(id) } })
    try {
      for (const id of ['a', 'b', 'c', 'd']) { weights.set(id, 100); note(id, 100, true, rows(100), 900) }
      touch('a'); weights.set('e', 100); note('e', 100, true, rows(100), 900)
      weights.set('f', 100); note('f', 100, true, rows(100), 900)
      evict('f')
      expect(removed).toContain('b')
      expect(removed).not.toContain('a')
      expect(cached('f')!.rows).toHaveLength(TAIL)
    } finally { off(); ids(); listener() }
  })
  it('does not reconcile a compact cursor against rows it no longer retains', async () => {
    call.mockResolvedValue(page()); await requestEarlier()
    const fresh = rows(50, 950)
    expect(reconcile('s1', fresh, true, 950, 1000)).toEqual({ rows: fresh, has: true, oldest: 950 })
  })
})
