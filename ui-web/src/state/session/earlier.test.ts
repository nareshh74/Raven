import { beforeEach, describe, expect, it, vi } from 'vitest'

const { call, render, flags } = vi.hoisted(() => ({ call: vi.fn(), render: vi.fn(), flags: { busy: false } }))
vi.mock('../../rpc/gateway', () => ({ gateway: () => ({ call }) }))
vi.mock('../../features/transcript/source', () => ({ renderHistory: render }))
vi.mock('../../features/composer/mount', () => ({ turn: { busy: () => flags.busy } }))
vi.mock('../../lib/session', () => ({ current: () => 's1' }))

import { loadEarlier, note, snapshot } from './earlier'

beforeEach(() => { vi.stubGlobal('document', { getElementById: () => null }); call.mockReset(); render.mockReset(); flags.busy = false; note('s1', 50, true) })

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
    call.mockImplementation(async () => { sc.scrollHeight = 1600; return { messages: new Array(150).fill({ role: 'user' }), has_more: true } })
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
})

describe('session switch', () => {
  it('a reset forgets the truncated conversation so a draft shows no button', () => {
    note('', 0, false)
    expect(snapshot()).toMatchObject({ id: '', has: false })
  })
})
