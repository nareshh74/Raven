import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const { call, render, prepend, flags, idleListeners } = vi.hoisted(() => ({
  call: vi.fn(),
  render: vi.fn(),
  prepend: vi.fn(),
  flags: { busy: false },
  idleListeners: new Set<() => void>(),
}))
vi.mock('../../rpc/gateway', () => ({ gateway: () => ({ call }) }))
vi.mock('../../features/transcript/source', () => ({
  renderHistory: render,
  prependHistory: (messages: unknown[], afterState?: () => void) => {
    afterState?.()
    prepend(messages)
  },
  historyVersion: () => '',
}))
vi.mock('../../features/composer/mount', () => ({
  turn: {
    busy: () => flags.busy,
    onIdle: (fn: () => void) => { idleListeners.add(fn); return () => { idleListeners.delete(fn) } },
  },
}))
const cur = vi.hoisted(() => ({ id: 's1' }))
vi.mock('../../lib/session', () => ({ current: () => cur.id }))

import { BUDGET, LOOKAHEAD, TAIL, _resetForTests, cached, cancel, currentGeneration, loadEarlier, needsPrefetch, note, onEvict, reconcile, registerEvictionGuard, registerParkedIds, registerWeight, snapshot, touch, viewed } from './earlier'
beforeEach(() => { _resetForTests(); vi.useFakeTimers(); cur.id = 's1'; vi.stubGlobal('document', { getElementById: () => null }); call.mockReset(); render.mockReset(); prepend.mockReset(); flags.busy = false; note('s1', 50, true) })
afterEach(() => { note('', 0, false); vi.useRealTimers(); vi.unstubAllGlobals() })

describe('load earlier', () => {
  it('re-reads a longer tail from the end and repaints once', async () => {
    call.mockResolvedValue({ messages: new Array(150).fill({ role: 'user' }), has_more: false })
    await loadEarlier()
    expect(call).toHaveBeenCalledWith('session.resume', { session_id: 's1', before: 1e9, limit: 150 })
    expect(render).toHaveBeenCalledTimes(1)
    expect(snapshot()).toMatchObject({ count: 150, has: false, busy: false })
  })
  it('keeps the readers place and replaces rather than appends (no duplicates)', async () => {
    const sc = { scrollHeight: 1000, scrollTop: 0 }
    vi.stubGlobal('document', { getElementById: () => sc })
    call.mockResolvedValue({ messages: new Array(150).fill({ role: 'user' }), has_more: true })
    render.mockImplementation(() => { sc.scrollHeight = 1600 })
    await loadEarlier()
    expect(sc.scrollTop).toBe(600)
    expect(render.mock.calls[0]![0]).toHaveLength(150)
  })
  it('does nothing while a turn is live or when nothing is older', async () => {
    flags.busy = true
    await loadEarlier()
    note('s1', 50, false)
    flags.busy = false
    await loadEarlier()
    expect(call).not.toHaveBeenCalled()
  })
  it('preserves the position reached while a request was pending', async () => {
    const sc = { scrollHeight: 1000, scrollTop: 300 }
    vi.stubGlobal('document', { getElementById: () => sc })
    let done!: (value: unknown) => void
    call.mockReturnValue(new Promise((resolve) => { done = resolve }))
    render.mockImplementation(() => { sc.scrollHeight = 1600 })
    const pending = loadEarlier(true)
    sc.scrollTop = 100
    done({ messages: new Array(150).fill({ role: 'user' }), has_more: true })
    await pending
    expect(sc.scrollTop).toBe(700)
  })
})

describe('session switch', () => {
  it('a reset forgets the truncated conversation so a draft shows no button', () => {
    note('', 0, false)
    expect(snapshot()).toMatchObject({ id: '', has: false })
  })
})

describe('background prefetch', () => {
  const view = (top: number) => viewed(snapshot().id, snapshot().count * top / 1000)
  it('prefetches when fewer than 2 batches sit above the viewport', () => {
    note('s1', 500, true); view(100)
    expect(needsPrefetch()).toBe(true)
  })
  it('stops once 2 batches are loaded above (viewing batch 5 of 10 -> 4,3 loaded)', () => {
    note('s1', 500, true); view(600)
    expect(needsPrefetch()).toBe(false)
  })
  it('no prefetch for short sessions, live turns, or after an auto failure', async () => {
    note('s1', 50, false); view(0); expect(needsPrefetch()).toBe(false)
    note('s1', 50, true); flags.busy = true; expect(needsPrefetch()).toBe(false)
    flags.busy = false; call.mockRejectedValue(new Error('x'))
    await loadEarlier(true)
    expect(needsPrefetch()).toBe(false)
    expect(call).toHaveBeenCalledTimes(1)
  })
})

describe('prefetch chain', () => {
  const view = (top: number) => viewed(snapshot().id, snapshot().count * top / 1000)
  it('dedupes in flight and ignores a result after a session switch', async () => {
    let done!: (v: unknown) => void
    call.mockReturnValue(new Promise((r) => { done = r }))
    const a = loadEarlier(true); const b = loadEarlier(true)
    note('s2', 0, false)
    done({ messages: new Array(150).fill({}), has_more: true })
    await Promise.all([a, b])
    expect(call).toHaveBeenCalledTimes(1)
    expect(render).not.toHaveBeenCalled()
  })
  it('a 10-batch session viewed at batch 5 holds 4 and 3 already', () => {
    note('s1', 900, true); view(400)
    expect(needsPrefetch()).toBe(false)
    view(150) // viewing batch 2: below lookahead, fetch
    expect(needsPrefetch()).toBe(true)
  })
})

describe('lru cache', () => {
  const rows = (n: number) => new Array(n).fill({ role: 'user' })
  it('evicts least recently viewed rather than FIFO, and preserves metadata even on full row drop', () => {
    note('a', 350, true, rows(350), 650)
    note('b', 350, true, rows(350), 650)
    // Revisit A so B becomes least recently viewed (LRU != FIFO).
    touch('a')
    note('c', 500, true, rows(500), 500)
    expect(cached('c')!.rows).toHaveLength(500)
    expect(cached('a')!.rows).toHaveLength(350)
    expect(cached('b')!.rows).toHaveLength(TAIL)
    expect(cached('b')!.has).toBe(true)
    expect(cached('b')!.oldest).toBe(650 + 350 - TAIL)
    // Add heavy pressure to force full cached-row eviction on B while clearing stale cursor so revisit reloads from tail.
    note('d', BUDGET, true, rows(BUDGET), 0)
    expect(cached('b')).toEqual({ rows: [], has: true })
  })
  it('accounts for draft-started parked lanes without cache entries in the memory budget', () => {
    const parkedWeight = new Map<string, number>([['draft-1', 600]])
    const evicted: Array<{ id: string; full: boolean }> = []
    const offIds = registerParkedIds(() => parkedWeight.keys())
    const offWeight = registerWeight((id) => parkedWeight.get(id) ?? 0)
    const offEvict = onEvict((id, full) => {
      evicted.push({ id, full })
      if (parkedWeight.has(id)) parkedWeight.set(id, TAIL)
    })
    try {
      touch('draft-1')
      note('b', 600, true, rows(600), 400)
      expect(evicted).toEqual([{ id: 'draft-1', full: false }])
      expect(parkedWeight.get('draft-1')).toBe(TAIL)
      expect(cached('draft-1')).toEqual({ rows: [], has: true })
    } finally {
      offIds()
      offWeight()
      offEvict()
    }
  })
  it('counts parked segment weight in the memory budget alongside cached rows', () => {
    const parkedWeight = new Map<string, number>([['a', 800]])
    const offWeight = registerWeight((id) => parkedWeight.get(id) ?? 0)
    const evicted: Array<[string, boolean]> = []
    const offEvict = onEvict((id, full) => {
      evicted.push([id, full])
      parkedWeight.set(id, TAIL)
    })
    note('a', 50, true, rows(50), 950)
    note('b', 400, true, rows(400), 600)
    expect(evicted).toEqual([['a', false]])
    expect(cached('a')!.has).toBe(true)
    offEvict()
    offWeight()
  })
  it('revisiting an evicted conversation prefetches again', () => {
    note('a', 600, true, rows(600)); note('b', 600, true, rows(600))
    cur.id = 'a'
    note('a', TAIL, cached('a')!.has, cached('a')!.rows); view0()
    expect(snapshot().has).toBe(true)
    expect(needsPrefetch()).toBe(true)
  })
})
function view0() { viewed(snapshot().id, 0) }

describe('required scenarios', () => {
  it('eagerly loads batches 4 and 3 when viewing batch 5 of 10, then advances lookahead', async () => {
    const rows = Array.from({ length: 1000 }, (_, i) => ({ role: 'user', text: `message ${i}` }))
    const sc = { scrollHeight: 600, scrollTop: 0 }
    vi.stubGlobal('document', { getElementById: () => sc })
    note('s1', 600, true, rows.slice(400))
    viewed('s1', 0)
    call.mockImplementation(async (_method, params) => {
      return { messages: rows.slice(-params.limit), has_more: params.limit < rows.length }
    })
    render.mockImplementation((messages) => { sc.scrollHeight = messages.length })
    await vi.advanceTimersByTimeAsync(450)
    expect(call.mock.calls.map((c) => c[1].limit)).toEqual([700, 800])
    expect(cached('s1')!.rows[0]).toEqual(rows[200])
    expect(sc.scrollTop).toBe(200)
    sc.scrollTop = 100
    viewed('s1', 100)
    // The reader is now at batch 4; moving earlier triggers the next batch without manual scheduling.
    await vi.advanceTimersByTimeAsync(300)
    expect(call.mock.calls.map((c) => c[1].limit)).toEqual([700, 800, 900])
  })
  it('ignores an old request after switching away and back to the same conversation', async () => {
    let done!: (v: unknown) => void
    call.mockReturnValue(new Promise((resolve) => { done = resolve }))
    const pending = loadEarlier(true)
    note('s2', 20, false)
    note('s1', 30, false)
    done({ messages: new Array(150).fill({ role: 'user' }), has_more: true })
    await pending
    expect(render).not.toHaveBeenCalled()
    expect(snapshot()).toMatchObject({ id: 's1', count: 30, has: false })
  })
  it('ignores an in-flight request after the transcript unmounts', async () => {
    let done!: (v: unknown) => void
    call.mockReturnValue(new Promise((resolve) => { done = resolve }))
    const pending = loadEarlier(true)
    cancel('s1')
    done({ messages: new Array(150).fill({ role: 'user' }), has_more: true })
    await pending
    expect(render).not.toHaveBeenCalled()
    await vi.advanceTimersByTimeAsync(1000)
    expect(call).toHaveBeenCalledTimes(1)
  })
  it.each([0, 100, 200])('finishes a %i-row session without extra requests', async (count) => {
    note('s1', Math.min(count, 50), count > 50)
    call.mockImplementation(async (_method, params) => ({
      messages: new Array(Math.min(count, params.limit)).fill({ role: 'user' }),
      has_more: params.limit < count,
    }))
    await vi.advanceTimersByTimeAsync(1000)
    expect(snapshot()).toMatchObject({ count, has: false, busy: false })
    expect(call).toHaveBeenCalledTimes(count === 0 ? 0 : count === 100 ? 1 : 2)
  })
  it('pauses automatic loading at the budget while keeping manual loading available', async () => {
    note('s1', BUDGET, true)
    viewed('s1', 0)
    expect(needsPrefetch()).toBe(false)
    call.mockResolvedValue({ messages: new Array(BUDGET + 100).fill({ role: 'user' }), has_more: false })
    await loadEarlier()
    expect(snapshot().count).toBe(BUDGET + 100)
  })
  it('pauses a successful but non-progressing response instead of retrying forever', async () => {
    call.mockResolvedValue({ messages: new Array(50).fill({ role: 'user' }), has_more: true })
    await loadEarlier(true)
    expect(needsPrefetch()).toBe(false)
    await vi.advanceTimersByTimeAsync(1500)
    expect(call).toHaveBeenCalledTimes(1)
  })
  const viewAt = (top: number, h = 1000) => viewed(snapshot().id, snapshot().count * top / h)
  it('10 batches, viewing batch 5: 4 and 3 are already loaded, so nothing is fetched; moving earlier fetches again', async () => {
    // 10 batches of 100 rows; tail holds batches 10..5 (600 rows); the reader sits at the top of batch 5.
    note('s1', 600, true); viewAt(200, 600) // fraction 1/3 -> 200 rows above = batches 4 and 3 loaded
    expect(needsPrefetch()).toBe(false)
    viewAt(60, 600) // reader moved into batch 4: only 60 rows above
    expect(needsPrefetch()).toBe(true)
    call.mockResolvedValue({ messages: new Array(700).fill({}), has_more: true })
    await loadEarlier(true)
    expect(call).toHaveBeenCalledWith('session.resume', { session_id: 's1', before: 1e9, limit: 700 })
    expect(snapshot().count).toBe(700)
  })
  it('on open (reader at the tail) the first prefetch asks for one more batch', async () => {
    note('s1', 100, true); viewAt(0)
    expect(needsPrefetch()).toBe(true)
    call.mockResolvedValue({ messages: new Array(200).fill({}), has_more: true })
    await loadEarlier(true)
    expect(call).toHaveBeenCalledWith('session.resume', { session_id: 's1', before: 1e9, limit: 200 })
  })
  it('ignores an in-flight prefetch when the session switched: no repaint, state untouched', async () => {
    note('s1', 50, true)
    let done!: (v: unknown) => void
    call.mockReturnValue(new Promise((r) => { done = r }))
    const p = loadEarlier(true)
    expect(snapshot().busy).toBe(true)
    cur.id = 's2'; note('s2', 30, false)
    done({ messages: new Array(150).fill({}), has_more: true })
    await p
    expect(render).not.toHaveBeenCalled()
    expect(snapshot()).toMatchObject({ id: 's2', count: 30, has: false })
  })
  it('a failed background fetch ends the busy state, pauses the chain, and leaves the manual path', async () => {
    note('s1', 50, true); viewAt(0)
    call.mockRejectedValueOnce(new Error('x'))
    await loadEarlier(true)
    expect(snapshot()).toMatchObject({ busy: false, failed: true })
    expect(needsPrefetch()).toBe(false)
    call.mockResolvedValue({ messages: new Array(150).fill({}), has_more: false })
    await loadEarlier()
    expect(snapshot()).toMatchObject({ count: 150, has: false, busy: false })
  })
  it('revisit after eviction: the trimmed conversation reports older rows and prefetches them back', async () => {
    const rows = (n: number) => new Array(n).fill({ role: 'user' })
    note('a', 350, true, rows(350)); note('b', 350, true, rows(350)); note('c', 350, true, rows(350))
    const a = cached('a')!
    expect(a.rows).toHaveLength(TAIL)
    cur.id = 'a'; note('a', a.rows.length, a.has, a.rows); viewAt(0)
    expect(snapshot()).toMatchObject({ id: 'a', count: TAIL, has: true })
    expect(needsPrefetch()).toBe(true)
    call.mockResolvedValue({ messages: rows(150), has_more: true })
    cur.id = 'a'
    await loadEarlier(true)
    expect(snapshot().count).toBe(150)
    expect(call).toHaveBeenCalledWith('session.resume', { session_id: 'a', before: 1e9, limit: TAIL + 100 })
  })
  it('notifies eviction listeners and ignores stale cancel generations', () => {
    const evicted: string[] = []
    const off = onEvict((id) => { evicted.push(id) })
    const rows = (n: number) => new Array(n).fill({ role: 'user' })
    note('a', 600, true, rows(600))
    const oldGen = currentGeneration()
    note('b', 600, true, rows(600))
    expect(evicted).toEqual(['a'])
    cancel('b', oldGen)
    expect(snapshot()).toMatchObject({ id: 'b', paused: false })
    expect(needsPrefetch()).toBe(false)
    note('s1', 100, true, rows(100))
    const gen1 = currentGeneration()
    cancel('s1', oldGen)
    expect(needsPrefetch()).toBe(true)
    cancel('s1', gen1)
    expect(snapshot().paused).toBe(false)
    off()
  })
  it('re-arms prefetch automatically when a busy turn transitions to idle without polling', async () => {
    flags.busy = true
    note('s1', 50, true, new Array(50).fill({ role: 'user' }), 950, LOOKAHEAD)
    await vi.advanceTimersByTimeAsync(1000)
    expect(call).not.toHaveBeenCalled()
    call.mockImplementation(async (_method, params) => {
      const start = Math.max(0, params.before - params.limit)
      return {
        messages: new Array(params.before - start).fill({ role: 'user' }),
        oldest_index: start,
        has_more: start > 0,
      }
    })
    flags.busy = false
    idleListeners.forEach((fn) => fn())
    await vi.advanceTimersByTimeAsync(500)
    expect(call.mock.calls.map((c) => c[1])).toEqual([
      { session_id: 's1', before: 950, limit: 100 },
      { session_id: 's1', before: 850, limit: 100 },
    ])
    expect(snapshot()).toMatchObject({ id: 's1', count: 250, oldest: 750, busy: false })
  })
  it('deduplicates in-flight reads across rapid A -> B -> A switches and reconciles cached revisits', async () => {
    let finish!: (v: unknown) => void
    call.mockReturnValue(new Promise((resolve) => { finish = resolve }))
    const rows = Array.from({ length: 1000 }, (_, i) => ({ role: 'user', text: `m${i}` }))
    note('a', 100, true, rows.slice(900), 900, LOOKAHEAD)
    cur.id = 'a'
    const first = loadEarlier(true)
    expect(call).toHaveBeenCalledTimes(1)
    cur.id = 'b'; note('b', 50, false, rows.slice(950), 950)
    cur.id = 'a'; note('a', 100, true, rows.slice(900), 900, LOOKAHEAD)
    const second = loadEarlier(true)
    expect(call).toHaveBeenCalledTimes(1)
    finish({ messages: rows.slice(800, 900), oldest_index: 800, has_more: true })
    await Promise.all([first, second])
    expect(snapshot()).toMatchObject({ id: 'a', count: 200, oldest: 800 })
    const merged = reconcile('a', rows.slice(950), true, 950, 1000)
    expect(merged.rows).toHaveLength(200)
    expect(merged.oldest).toBe(800)
    expect(merged.rows[0]!.text).toBe('m800')
  })
  it('reconciles equal-length overlapping cached pages with fresh tail winning in the overlap', () => {
    const cachedSlice = Array.from({ length: 100 }, (_, i) => ({ role: 'user', text: `cached ${100 + i}` }))
    const freshSlice = Array.from({ length: 100 }, (_, i) => ({ role: 'user', text: `fresh ${110 + i}` }))
    // Cached [100, 200) (100 rows), fresh tail [110, 210) (100 rows, equal length, distinct overlap text).
    note('s1', 100, true, cachedSlice, 100)
    const merged = reconcile('s1', freshSlice, true, 110, 210)
    expect(merged.rows.map((r) => r.text)).toEqual([
      ...Array.from({ length: 10 }, (_, i) => `cached ${100 + i}`),
      ...Array.from({ length: 100 }, (_, i) => `fresh ${110 + i}`),
    ])
    expect(merged.oldest).toBe(100)
    expect(merged.has).toBe(true)
  })
  it('enforces the two-batch minimum even when the initial tail already exceeds 200 rows', async () => {
    const rows = Array.from({ length: 1000 }, (_, i) => ({ role: 'user', text: `m${i}` }))
    note('s1', 250, true, rows.slice(750), 750, LOOKAHEAD)
    viewed('s1', 240)
    expect(needsPrefetch()).toBe(true)
    call.mockImplementation(async (_method, params) => {
      const start = Math.max(0, params.before - params.limit)
      return { messages: rows.slice(start, params.before), oldest_index: start, has_more: start > 0 }
    })
    await vi.advanceTimersByTimeAsync(500)
    expect(call.mock.calls.map((c) => c[1])).toEqual([
      { session_id: 's1', before: 750, limit: 100 },
      { session_id: 's1', before: 650, limit: 100 },
    ])
    expect(snapshot()).toMatchObject({ count: 450, oldest: 550 })
    expect(needsPrefetch()).toBe(false)
  })
  it('caps automatic prefetch to remaining headroom at 950 active rows without overshooting 1000', async () => {
    const mk = (prefix: string, n: number) => Array.from({ length: n }, (_, i) => ({ role: 'user', text: `${prefix} ${i}` }))
    note('idle-1', 200, true, mk('idle-1', 200), 800)
    note('idle-2', 200, true, mk('idle-2', 200), 800)
    cur.id = 's1'
    note('s1', 950, true, mk('s1', 950), 500)
    viewed('s1', 0)
    expect(cached('idle-2')!.rows).toHaveLength(TAIL)
    expect(needsPrefetch()).toBe(true)
    call.mockImplementation(async (_method, params) => {
      const start = Math.max(0, params.before - params.limit)
      return { messages: mk('older', params.before - start), oldest_index: start, has_more: start > 0 }
    })
    await vi.advanceTimersByTimeAsync(500)
    expect(call.mock.calls.map((c) => c[1])).toEqual([
      { session_id: 's1', before: 500, limit: BUDGET - 950 },
    ])
    expect(snapshot()).toMatchObject({ id: 's1', count: BUDGET, oldest: 450, paused: true })
    expect(cached('s1')!.rows).toHaveLength(BUDGET)
    expect(needsPrefetch()).toBe(false)
    await vi.advanceTimersByTimeAsync(500)
    expect(call).toHaveBeenCalledTimes(1)
    await loadEarlier(false)
    expect(call.mock.calls[1]![1]).toEqual({ session_id: 's1', before: 450, limit: 100 })
    expect(snapshot()).toMatchObject({ id: 's1', count: BUDGET + 100, oldest: 350 })
  })
  it('subtracts protected parked weight from automatic headroom (900 active + 80 protected + 20 idle -> max 20 rows, total <= 1000)', async () => {
    const mk = (prefix: string, n: number) => Array.from({ length: n }, (_, i) => ({ role: 'user', text: `${prefix} ${i}` }))
    const offGuard = registerEvictionGuard((id) => id === 'protected-live')
    const offWeight = registerWeight((id) => (id === 'protected-live' ? 30 : 0))
    const offIds = registerParkedIds(() => ['protected-live', 'idle-parked'])
    try {
      note('protected-live', 50, true, mk('protected-live', 50), 200)
      note('idle-parked', 20, true, mk('idle-parked', 20), 200)
      cur.id = 's1'
      note('s1', 900, true, mk('s1', 900), 500)
      viewed('s1', 0)
      expect(needsPrefetch()).toBe(true)
      call.mockImplementation(async (_method, params) => {
        const start = Math.max(0, params.before - params.limit)
        return { messages: mk('older', params.before - start), oldest_index: start, has_more: start > 0 }
      })
      await vi.advanceTimersByTimeAsync(500)
      expect(call.mock.calls.map((c) => c[1])).toEqual([
        { session_id: 's1', before: 500, limit: 20 },
      ])
      expect(snapshot()).toMatchObject({ id: 's1', count: 920, oldest: 480, paused: true })
      expect(cached('s1')!.rows).toHaveLength(920)
      expect(cached('protected-live')!.rows).toHaveLength(50)
      expect(cached('idle-parked')!.rows).toHaveLength(0)
      const totalUnits = cached('s1')!.rows.length + cached('protected-live')!.rows.length + 30 + cached('idle-parked')!.rows.length
      expect(totalUnits).toBeLessThanOrEqual(BUDGET)
      expect(needsPrefetch()).toBe(false)
      await vi.advanceTimersByTimeAsync(500)
      expect(call).toHaveBeenCalledTimes(1)
    } finally {
      offGuard()
      offWeight()
      offIds()
    }
  })
  it('tops up partial retained prefixes (150 rows) to two full batches and skips extra fetches at >=200 retained rows', async () => {
    const rows = Array.from({ length: 1000 }, (_, i) => ({ role: 'user', text: `m${i}` }))
    call.mockImplementation(async (_method, params) => {
      const start = Math.max(0, params.before - params.limit)
      return { messages: rows.slice(start, params.before), oldest_index: start, has_more: start > 0 }
    })
    note('s1', 250, true, rows.slice(750), 750, LOOKAHEAD, 150)
    expect(needsPrefetch()).toBe(true)
    await vi.advanceTimersByTimeAsync(500)
    expect(call.mock.calls.map((c) => c[1])).toEqual([
      { session_id: 's1', before: 750, limit: 50 },
    ])
    expect(snapshot()).toMatchObject({ id: 's1', count: 300, oldest: 700, busy: false })
    expect(needsPrefetch()).toBe(false)

    call.mockClear()
    note('s1', 300, true, rows.slice(700), 700, LOOKAHEAD, 200)
    expect(needsPrefetch()).toBe(false)
    await vi.advanceTimersByTimeAsync(500)
    expect(call).not.toHaveBeenCalled()
    expect(snapshot()).toMatchObject({ id: 's1', count: 300, oldest: 700, busy: false })
  })
})
