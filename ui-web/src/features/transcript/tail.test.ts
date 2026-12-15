// @vitest-environment happy-dom
import { beforeEach, describe, expect, it, vi } from 'vitest'

import { _resetForTests, atConversationEnd, down, isStuck, preserveAnchor, setStuck } from './tail'

describe('transcript tail ownership', () => {
  beforeEach(() => {
    _resetForTests()
    document.body.innerHTML = '<div id="scroll"></div>'
  })

  it('follows new output only while the reader is stuck to the tail', () => {
    const scroll = document.getElementById('scroll')!
    Object.defineProperty(scroll, 'scrollHeight', { value: 900, configurable: true })
    const scrollTo = vi.fn()
    scroll.scrollTo = scrollTo

    down()
    expect(scrollTo).toHaveBeenCalledWith({ top: 900, behavior: 'instant' })

    setStuck(false)
    expect(isStuck()).toBe(false)
    down()
    expect(scrollTo).toHaveBeenCalledTimes(1)
  })
})

describe('the end of a window short of the tail is not the conversation end', () => {
  const box = (scrollHeight: number, scrollTop: number, clientHeight: number): {
    scrollHeight: number; scrollTop: number; clientHeight: number
  } => ({ scrollHeight, scrollTop, clientHeight })

  it('needs both the box at its end and the window at the conversation tail', () => {
    expect(atConversationEnd(box(900, 400, 500), 0)).toBe(true)
    expect(atConversationEnd(box(900, 395, 500), 0)).toBe(false)
    expect(atConversationEnd(box(900, 400, 500), 42)).toBe(false)
    expect(atConversationEnd(box(900, 395, 500), 42)).toBe(false)
  })
})

describe('earlier history prepended into an open conversation', () => {
  const setup = (): { scroll: HTMLElement; scrollTo: ReturnType<typeof vi.fn>; grow: () => void } => {
    _resetForTests()
    document.body.innerHTML = '<div id="scroll"><div id="stage"><div class="turn" data-ask="a"></div></div></div>'
    const scroll = document.getElementById('scroll')!
    let height = 1000
    Object.defineProperty(scroll, 'scrollHeight', { get: () => height, configurable: true })
    Object.defineProperty(scroll, 'clientHeight', { value: 500, configurable: true })
    scroll.scrollTop = 0
    const scrollTo = vi.fn()
    scroll.scrollTo = scrollTo
    scroll.getBoundingClientRect = () => ({ top: 0, bottom: 500 } as DOMRect)
    document.querySelector('.turn')!.getBoundingClientRect = () => ({ top: 10, bottom: 100 } as DOMRect)
    return { scroll, scrollTo, grow: () => { height = 3000 } }
  }

  it('keeps a reader who follows the tail at the latest message', () => {
    const { scrollTo, grow } = setup()
    preserveAnchor(grow)
    expect(scrollTo).toHaveBeenCalledWith({ top: 3000, behavior: 'instant' })
  })

  it('keeps a reader who scrolled up at their anchor', () => {
    const { scrollTo, grow } = setup()
    setStuck(false)
    preserveAnchor(grow)
    expect(scrollTo).not.toHaveBeenCalledWith({ top: 3000, behavior: 'instant' })
  })
})
