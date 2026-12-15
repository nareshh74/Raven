// @vitest-environment happy-dom
/* placeholder read the scroller's own geometry. With a
   Lane Window that stops short of the tail, that geometry is the window's, not
   the conversation's: reaching the window's bottom must not turn tail-follow
   on, or the next append replaces the window with the conversation's last 20
   turns and the reader is moved to the tail. */
import { act } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import { setTranslator } from '../../i18n/t'
import * as confirmStore from '../../state/confirm'
import * as pageStore from '../../state/page'
import { setSources } from '../../state/sources'
import { installWsPane } from '../../test/wsPaneHarness'
import * as mount from '../transcript/mount'
import * as store from '../transcript/store'
import * as tail from '../transcript/tail'
import * as composer from './store'

import type { HistoryMessage, TranscriptSource } from '../transcript/types'

;(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true

const wire = (): void => {
  setTranslator((key) => `en:${key}`)
  installWsPane()
  vi.spyOn(pageStore, 'show').mockImplementation(() => {})
  vi.spyOn(confirmStore, 'ask').mockImplementation((_t, _b, _l, fn) => fn())
  const source: TranscriptSource = {
    clean: (t) => String(t == null ? '' : t).trim(),
    okOf: (_n, p) => !/^\s*(error|traceback|failed)\b/i.test(p),
  }
  setSources({ transcript: source })
  document.body.innerHTML = '<div id="scroll"><div class="col" id="stage"></div></div>'
    + '<button class="backpill chrome-toppill" id="toppill" hidden></button>'
    + '<button class="backpill" id="backpill" hidden></button>'
}

/* Fifty question-and-answer turns a minute apart. */
const turns = (n: number): HistoryMessage[] => {
  const t0 = Date.parse('2026-11-13T08:00:00Z')
  const out: HistoryMessage[] = []
  for (let i = 1; i <= n; i += 1) {
    const at = new Date(t0 + i * 60_000).toISOString()
    out.push({ role: 'user', text: `question ${i}`, timestamp: at })
    out.push({ role: 'assistant', text: `answer ${i}`, timestamp: at })
  }
  return out
}

const scroller = (): HTMLElement => document.getElementById('scroll') as HTMLElement
const idOf = (n: number): number =>
  mount.shownLane()!.segs.find((s) => s.kind === 'ask' && s.body === `question ${n}`)!.id

/* The scroller's size, which happy-dom does not lay out. */
const size = (height: number, client: number, top: number): void => {
  const sc = scroller()
  Object.defineProperty(sc, 'scrollHeight', { configurable: true, value: height })
  Object.defineProperty(sc, 'clientHeight', { configurable: true, value: client })
  sc.scrollTop = top
}

beforeEach(() => {
  store._resetForTests()
  tail._resetForTests()
  composer._resetForTests()
  wire()
})

describe('opening a conversation lands at the latest message', () => {
  it('down() from a window short of the tail commits winTo = 0 and scrolls to the committed height', () => {
    act(() => { mount.history(turns(50)) })
    act(() => { mount.reveal(idOf(5)) })
    expect(mount.shownLane()!.winTo).not.toBe(0)
    const to = vi.spyOn(scroller(), 'scrollTo').mockImplementation(() => {})
    /* Geometry differs across the commit: the window's 2000px before, the tail's 7000px after. */
    size(2000, 500, 100)
    Object.defineProperty(scroller(), 'scrollHeight', { configurable: true, get: () => (mount.shownLane()!.winTo === 0 ? 7000 : 2000) })
    act(() => { tail.down() })
    expect(mount.shownLane()!.winTo).toBe(0)
    expect(to).toHaveBeenLastCalledWith({ top: 7000, behavior: 'instant' })
    expect(to).not.toHaveBeenCalledWith({ top: 2000, behavior: 'instant' })
  })

  it('a retained-host return re-arms stale stuck=false and lands at latest', () => {
    act(() => { mount.history(turns(50)) })
    tail.setStuck(false)
    /* registry.switchTo/resume path: loadDraft runs before the lane is back. */
    act(() => { composer.loadDraft('b') })
    expect(tail.isStuck()).toBe(true)
    const to = vi.spyOn(scroller(), 'scrollTo').mockImplementation(() => {})
    size(6000, 500, 0)
    act(() => { tail.down() })
    expect(to).toHaveBeenLastCalledWith({ top: 6000, behavior: 'instant' })
  })

  it('an earlier-history prepend keeps a follower at latest and a reader anchored', () => {
    act(() => { mount.history(turns(50)) })
    const older: HistoryMessage[] = [{ role: 'user', text: 'older q' }, { role: 'assistant', text: 'older a' }]
    const sc = scroller()
    const to = vi.spyOn(sc, 'scrollTo').mockImplementation(() => {})
    size(3000, 500, 2500)
    act(() => { tail.preserveAnchor(() => mount.prependHistory(older)) })
    expect(to).toHaveBeenLastCalledWith({ top: 3000, behavior: 'instant' })
    expect(tail.isStuck()).toBe(true)

    tail.setStuck(false)
    to.mockClear()
    act(() => { tail.preserveAnchor(() => mount.prependHistory(older)) })
    expect(to).not.toHaveBeenCalledWith({ top: 3000, behavior: 'instant' })
    expect(tail.isStuck()).toBe(false)
  })
})
