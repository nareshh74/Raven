// @vitest-environment happy-dom
import { beforeEach, describe, expect, it } from 'vitest'

import * as tail from '../transcript/tail'
import * as composer from './store'

const mountBox = (stage: boolean): HTMLElement => {
  document.body.innerHTML = `<div id="scroll"><div id="stage">${stage ? '<div class="turn"></div>' : ''}</div></div>`
  const sc = document.getElementById('scroll')!
  Object.defineProperty(sc, 'scrollHeight', { value: 2000, configurable: true })
  Object.defineProperty(sc, 'clientHeight', { value: 500, configurable: true })
  sc.scrollTo = (({ top }: ScrollToOptions) => { sc.scrollTop = Math.min(top ?? 0, 1500) }) as typeof sc.scrollTo
  return sc
}

describe('composer scroll listener intent', () => {
  beforeEach(() => { tail._resetForTests(); composer.loadDraft('a') })

  it('ignores programmatic placement and an emptied stage, honours a real upward scroll', () => {
    const sc = mountBox(true)
    sc.scrollTop = 1500
    composer.scrolled()
    tail.correctScroll(sc, 1000)
    composer.scrolled()
    expect(tail.isStuck()).toBe(true)
    const empty = mountBox(false)
    empty.scrollTop = 0
    composer.scrolled()
    expect(tail.isStuck()).toBe(true)
    const live = mountBox(true)
    live.scrollTop = 1000
    composer.scrolled()
    live.scrollTop = 200
    composer.scrolled()
    expect(tail.isStuck()).toBe(false)
  })

  it('opening a conversation drops stale reader intent; pinFollower only moves followers', () => {
    tail.setStuck(false)
    composer.loadDraft('b')
    expect(tail.isStuck()).toBe(true)
    const sc = mountBox(true)
    composer.pinFollower()
    expect(sc.scrollTop).toBe(1500)
    tail.setStuck(false)
    sc.scrollTop = 300
    composer.pinFollower()
    expect(sc.scrollTop).toBe(300)
  })
})
