// @vitest-environment happy-dom
/* Session autopilot writes, draft promotion, and pending-write isolation. */

import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { FixtureTransport } from '../rpc/fixtureTransport'
import { setGateway } from '../rpc/gateway'
import * as autopilot from './autopilot'
import { _resetForTests as resetRegistry, adopt } from './session/registry'

vi.mock('./toast', () => ({ show: vi.fn() }))

const KEY = 'agents.defaults.autopilotMode'
let transport: FixtureTransport

beforeEach(() => {
  resetRegistry()
  autopilot._resetForTests()
  adopt('autopilot-one')
  transport = new FixtureTransport({
    'config.get': { config: { [KEY]: 'balanced' } },
    'config.set': { applied: true, previous: null },
  })
  setGateway(transport)
})

afterEach(() => { setGateway(null) })

describe('conversation autopilot state', () => {
  it('persists only to the selected session and keeps another session independent', async () => {
    await autopilot.load()
    await autopilot.pickSession('auto')
    expect(transport.calls.at(-1)).toEqual({
      method: 'config.set', params: { key: KEY, value: 'auto', scope: 'session', session_id: 'autopilot-one' },
    })
    adopt('autopilot-two')
    expect(autopilot.get().loaded).toBe(false)
    await autopilot.load()
    expect(autopilot.get().session).toBe('balanced')
    adopt('autopilot-one')
    expect(autopilot.get().session).toBe('auto')
  })

  it('stages a draft pick until promotion and never writes an unpicked default', async () => {
    const rt = adopt(null)
    await autopilot.load()
    expect(autopilot.applyDraft(rt, 'made')).toBeUndefined()
    await autopilot.pickSession('manual')
    expect(transport.calls.filter((c) => c.method === 'config.set')).toEqual([])
    await autopilot.applyDraft(rt, 'made')
    expect(transport.calls.at(-1)?.params).toEqual({ key: KEY, value: 'manual', scope: 'session', session_id: 'made' })
    expect(autopilot.applyDraft(rt, 'made')).toBeUndefined()
  })

  it('clears staged choices and subscribers when reset with a reused runtime', async () => {
    const rt = adopt(null)
    await autopilot.pickSession('manual')
    const listener = vi.fn()
    autopilot.subscribe(listener)
    autopilot._resetForTests()
    await autopilot.load()
    expect(autopilot.applyDraft(rt, 'made')).toBeUndefined()
    expect(listener).not.toHaveBeenCalled()
  })

  it('does not claim a refused write succeeded, and a waiting send rejects', async () => {
    await autopilot.load()
    let refuse: (reply: { applied: boolean; previous: null }) => void = () => {}
    setGateway(new FixtureTransport({
      'config.set': () => new Promise((resolve) => { refuse = resolve }),
    }))
    const rt = adopt('autopilot-one')
    const saving = autopilot.pickSession('auto')
    const waiting = autopilot.ready(rt)
    const rejected = expect(waiting).rejects.toThrow()
    refuse({ applied: false, previous: null })
    await saving
    await rejected
    expect(autopilot.get().session).toBe('balanced')
    expect(autopilot.get().error).toBeTruthy()
    expect(autopilot.get().saving).toBe(false)
  })

  it('does not let a stale read overwrite a newer pick or a different conversation', async () => {
    let answer: (reply: { config: Record<string, string> }) => void = () => {}
    setGateway(new FixtureTransport({
      'config.get': () => new Promise((resolve) => { answer = resolve }),
      'config.set': { applied: true, previous: null },
    }))
    const loading = autopilot.load()
    await autopilot.pickSession('auto')
    adopt('autopilot-two')
    answer({ config: { [KEY]: 'manual' } })
    await loading
    expect(autopilot.get().loaded).toBe(false)
    adopt('autopilot-one')
    expect(autopilot.get().session).toBe('auto')
  })
})
