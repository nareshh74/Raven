/* The Lane Window's arithmetic: which stretch of a lane is mounted, counted in
 * turns and always cut at a segment that opens one. */
import { describe, expect, it } from 'vitest'

import { clampWin, endIndex, MAX_MOUNTED_TURNS, mountedTurns, opens, revealWin, startIndex, tailFrom, widenFrom, widenTo, widenWin } from './laneWindow'

import type { Seg } from './types'

const seg = (id: number, kind: Seg['kind'], extra: Record<string, unknown> = {}): Seg =>
  ({ id, v: 0, kind, ...extra }) as unknown as Seg

/* Openings at ids 2, 5, 8 and 10 (indexes 1, 4, 7, 9): a leading note, a mid-turn
   ask that opens nothing, and a delivered result that opens a turn of its own. */
const SEGS: Seg[] = [
  seg(1, 'note'),
  seg(2, 'ask'), seg(3, 'fold'), seg(4, 'answer'),
  seg(5, 'ask'), seg(6, 'ask', { midTurn: true }), seg(7, 'answer'),
  seg(8, 'sdlv'), seg(9, 'answer'),
  seg(10, 'ask'), seg(11, 'answer'),
]

/* Ten turns: question `n * 10` opens turn n, its answer is `n * 10 + 1`. */
const TEN: Seg[] = Array.from({ length: 10 }, (_, i) => [seg((i + 1) * 10, 'ask'), seg((i + 1) * 10 + 1, 'answer')]).flat()

describe('opens', () => {
  it('is a question that opened a turn, or a delivered result', () => {
    expect(SEGS.filter(opens).map((s) => s.id)).toEqual([2, 5, 8, 10])
  })
})

describe('startIndex and endIndex', () => {
  it('reach the ends of the lane for 0 and for an id the lane no longer holds', () => {
    expect(startIndex(SEGS, 0)).toBe(0)
    expect(startIndex(SEGS, 999)).toBe(0)
    expect(endIndex(SEGS, 0)).toBe(SEGS.length)
    expect(endIndex(SEGS, 999)).toBe(SEGS.length)
  })

  it('are the indexes of the openings the window starts and stops at', () => {
    expect(startIndex(SEGS, 8)).toBe(7)
    expect(endIndex(SEGS, 8)).toBe(7)
  })
})

describe('tailFrom', () => {
  it('starts the window at the opening of the last N turns', () => {
    expect(tailFrom(SEGS, 2)).toBe(8)
    expect(tailFrom(SEGS, 3)).toBe(8) // the mid-turn ask is a mounted .turn.me too
    expect(tailFrom(SEGS, 4)).toBe(5)
  })

  it('mounts the whole lane when it holds no more turns than the window', () => {
    expect(tailFrom(SEGS, 5)).toBe(0)
    expect(tailFrom(SEGS, 20)).toBe(0)
    expect(tailFrom([], 20)).toBe(0)
  })
})

describe('widenFrom', () => {
  it('moves the start N turns earlier', () => {
    expect(widenFrom(SEGS, 8, 1)).toBe(5)
    expect(widenFrom(SEGS, 10, 2)).toBe(5)
  })

  it('reaches the start of the lane, leading notes included, once no N turns are left', () => {
    expect(widenFrom(SEGS, 8, 2)).toBe(0)
    expect(widenFrom(SEGS, 0, 5)).toBe(0)
  })
})

describe('widenTo', () => {
  it('moves the end N turns later', () => {
    expect(widenTo(SEGS, 5, 1)).toBe(8)
    expect(widenTo(SEGS, 5, 2)).toBe(10)
  })

  it('reaches the tail once no N turns are left, and stays there', () => {
    expect(widenTo(SEGS, 5, 3)).toBe(0)
    expect(widenTo(SEGS, 0, 1)).toBe(0)
  })
})

describe('revealWin', () => {
  it('keeps the window when the segment is already mounted, or unknown', () => {
    expect(revealWin(TEN, { from: 90, to: 0 }, 91, 3)).toEqual({ from: 90, to: 0 })
    expect(revealWin(TEN, { from: 90, to: 0 }, 999, 3)).toEqual({ from: 90, to: 0 })
    expect(revealWin(TEN, { from: 20, to: 50 }, 41, 3)).toEqual({ from: 20, to: 50 })
  })

  it('mounts N turns from the one that holds a segment far above the window', () => {
    expect(revealWin(TEN, { from: 90, to: 0 }, 21, 3)).toEqual({ from: 20, to: 50 })
  })

  it('grows the window up to a segment whose N turns reach it', () => {
    expect(revealWin(TEN, { from: 90, to: 0 }, 71, 3)).toEqual({ from: 70, to: 0 })
    expect(revealWin(TEN, { from: 90, to: 0 }, 61, 3)).toEqual({ from: 60, to: 0 })
  })

  it('mounts N turns from the one that holds a segment far below the window', () => {
    expect(revealWin(TEN, { from: 20, to: 50 }, 71, 3)).toEqual({ from: 70, to: 100 })
    expect(revealWin(TEN, { from: 20, to: 50 }, 101, 3)).toEqual({ from: 100, to: 0 })
  })

  it('grows the window down to a segment just past its end', () => {
    expect(revealWin(TEN, { from: 20, to: 50 }, 51, 3)).toEqual({ from: 20, to: 80 })
  })

  it('starts at the lane itself for a segment before the first opening', () => {
    expect(revealWin(SEGS, { from: 8, to: 0 }, 1, 1)).toEqual({ from: 0, to: 5 })
  })
})

describe('mountedTurns', () => {
  it('counts the openings inside the window', () => {
    expect(mountedTurns(SEGS, { from: 8, to: 0 })).toBe(2)
    expect(mountedTurns(SEGS, { from: 0, to: 0 })).toBe(4)
    expect(mountedTurns(TEN, { from: 20, to: 50 })).toBe(3)
  })

  describe('bidirectional bounds', () => {
    const many = Array.from({ length: 200 }, (_, i) => [seg(i * 2 + 1, 'ask'), seg(i * 2 + 2, 'answer')]).flat()
    it('keeps both sweeps bounded and turn-aligned', () => {
      let win = { from: 361, to: 0 }
      for (let i = 0; i < 9; i++) {
        win = widenWin(many, win, 'top')
        expect(mountedTurns(many, win)).toBeLessThanOrEqual(MAX_MOUNTED_TURNS)
        expect(win.from === 0 || opens(many[startIndex(many, win.from)]!)).toBe(true)
      }
      expect(win.from).toBe(0)
      for (let i = 0; i < 9; i++) {
        win = widenWin(many, win, 'bottom')
        expect(mountedTurns(many, win)).toBeLessThanOrEqual(MAX_MOUNTED_TURNS)
        expect(win.to === 0 || opens(many[endIndex(many, win.to)]!)).toBe(true)
      }
      expect(win.to).toBe(0)
    })
    it('protects visible segments even when they are not turn openers', () => {
      const down = widenWin(many, { from: 1, to: 121 }, 'bottom', [4])
      expect(startIndex(many, down.from)).toBeLessThanOrEqual(3)
      expect(mountedTurns(many, down)).toBeLessThanOrEqual(MAX_MOUNTED_TURNS)
      const up = widenWin(many, { from: 161, to: 281 }, 'top', [278])
      expect(endIndex(many, up.to)).toBeGreaterThan(277)
      expect(mountedTurns(many, up)).toBeLessThanOrEqual(MAX_MOUNTED_TURNS)
    })
    it('enforces the strict 60-turn hard cap even when a tall protected turn spans the opposite edge', () => {
      // Window mounts turns 80..139 (60 turns: segs 161..280). Protected tall turn
      // at the far tail (turn 139, seg 278) prevents trimming the tail, so widening
      // upward must shrink the widening step to 0 instead of exceeding 60 turns.
      const upPinned = widenWin(many, { from: 161, to: 281 }, 'top', [278])
      expect(mountedTurns(many, upPinned)).toBeLessThanOrEqual(MAX_MOUNTED_TURNS)
      expect(endIndex(many, upPinned.to)).toBeGreaterThan(277)

      // Partial overscan at tail: protected turn at turn 129 (seg 259/260 -> idx 258/259)
      // leaves 10 offscreen turns at the tail that can be trimmed, so widening upward adds
      // only 10 turns (not 20) and stays strictly at 60 turns.
      const upPartial = widenWin(many, { from: 161, to: 281 }, 'top', [259])
      expect(mountedTurns(many, upPartial)).toBe(MAX_MOUNTED_TURNS)
      expect(startIndex(many, upPartial.from)).toBe(140)
      expect(endIndex(many, upPartial.to)).toBe(260)

      // Same symmetry when widening downward with a tall protected turn near the top.
      const downPartial = widenWin(many, { from: 1, to: 121 }, 'bottom', [21])
      expect(mountedTurns(many, downPartial)).toBe(MAX_MOUNTED_TURNS)
      expect(startIndex(many, downPartial.from)).toBe(20)
      expect(endIndex(many, downPartial.to)).toBe(140)

      // Full upward and downward sweep with a moving protected anchor never exceeds 60.
      let win = { from: 361, to: 0 }
      for (let i = 0; i < 15; i += 1) {
        const anchorSeg = many[startIndex(many, win.from) + 10]?.id ?? 1
        win = widenWin(many, win, 'top', [anchorSeg])
        expect(mountedTurns(many, win)).toBeLessThanOrEqual(MAX_MOUNTED_TURNS)
      }
    })
    it('uses slack before trimming and never widens an already complete edge', () => {
      const win = widenWin(many, { from: 361, to: 0 }, 'top')
      expect(win).toEqual({ from: 321, to: 0 })
      const next = widenWin(many, win, 'top')
      expect(next).toEqual({ from: 281, to: 0 })
      expect(widenWin(many, next, 'bottom')).toEqual(next)
    })
    it('enforces MAX_MOUNTED_TURNS on revealWin merges and clampWin', () => {
      // Window holds turns 151..200 (50 turns); revealing turn 136 merges with start (65 turns) -> clamped to 60 at head.
      const upMerge = revealWin(many, { from: 301, to: 0 }, 271, 20)
      expect(mountedTurns(many, upMerge)).toBe(MAX_MOUNTED_TURNS)
      expect(upMerge.from).toBe(271)
      expect(upMerge.to).toBe(391)

      // Window holds turns 11..70 (60 turns); revealing turn 71 merges with end (80 turns) -> clamped to 60 at tail.
      const downMerge = revealWin(many, { from: 21, to: 141 }, 141, 20)
      expect(mountedTurns(many, downMerge)).toBe(MAX_MOUNTED_TURNS)
      expect(downMerge.to).toBe(181)
      expect(downMerge.from).toBe(61)

      // clampWin trims head or tail strictly to MAX_MOUNTED_TURNS.
      expect(mountedTurns(many, clampWin(many, { from: 0, to: 0 }, 'tail'))).toBe(MAX_MOUNTED_TURNS)
      expect(clampWin(many, { from: 0, to: 0 }, 'head')).toEqual({ from: 0, to: 121 })
    })
  })
})

describe('mid-turn asks and edge widening', () => {
  const many: Seg[] = Array.from({ length: 61 }, (_, i) => [seg(i * 10 + 1, 'ask'), seg(i * 10 + 2, 'ask', { midTurn: true })]).flat()
  it('counts mid-turn asks in the mounted .turn.me budget', () => {
    const win = clampWin(many, { from: 0, to: 0 }, 'tail')
    const me = many.slice(startIndex(many, win.from)).filter((x) => x.kind === 'ask').length
    expect(me).toBeLessThanOrEqual(MAX_MOUNTED_TURNS)
  })
  it('widens past a padded buffer that pins the whole window once only visible rows are protected', () => {
    const segs: Seg[] = Array.from({ length: 200 }, (_, i) => [seg(i * 10 + 1, 'ask'), seg(i * 10 + 2, 'answer')]).flat()
    const from = segs[100 * 2]!.id
    const to = segs[160 * 2]!.id
    const everything = segs.slice(100 * 2, 160 * 2).map((x) => x.id)
    const blocked = widenWin(segs, { from, to }, 'top', everything)
    expect(blocked).toEqual({ from, to })
    const visible = widenWin(segs, { from, to }, 'top', everything.slice(0, 2))
    expect(visible.from).not.toBe(from)
  })
})

describe('.turn.me budget across paths', () => {
  const inj = (turns: number): Seg[] => Array.from({ length: turns }, (_, i) => [seg(i * 10 + 1, 'ask'), seg(i * 10 + 2, 'ask', { midTurn: true }), seg(i * 10 + 3, 'answer')]).flat()
  const me = (segs: Seg[], w: { from: number; to: number }): number =>
    segs.slice(startIndex(segs, w.from), endIndex(segs, w.to)).filter((x) => x.kind === 'ask').length
  it('widening with injected asks stays within 60', () => {
    const segs = inj(120)
    const w = widenWin(segs, { from: segs[60 * 3]!.id, to: 0 }, 'top')
    expect(me(segs, w)).toBeLessThanOrEqual(MAX_MOUNTED_TURNS)
  })
  it('the tail selection keeps injected asks within 20', () => {
    const segs = inj(120)
    expect(me(segs, { from: tailFrom(segs, 20), to: 0 })).toBeLessThanOrEqual(20)
  })
  it('a single turn holding more than 60 asks clamps without throwing', () => {
    const segs: Seg[] = [seg(1, 'ask'), ...Array.from({ length: 80 }, (_, i) => seg(i + 2, 'ask', { midTurn: true })), seg(100, 'answer')]
    expect(() => clampWin(segs, { from: 0, to: 0 }, 'tail')).not.toThrow()
    expect(() => clampWin(segs, { from: 0, to: 0 }, 'head')).not.toThrow()
    expect(() => widenWin(segs, { from: 0, to: 0 }, 'top')).not.toThrow()
    expect(tailFrom(segs, 20)).toBe(0)
  })
})

describe('widen never evicts protected visible rows', () => {
  const multi: Seg[] = Array.from({ length: 150 }, (_, i) => [seg(i * 10 + 1, 'ask'), ...[2, 3, 4].map((n) => seg(i * 10 + n, 'ask', { midTurn: true })), seg(i * 10 + 5, 'answer')]).flat()
  const me = (w: { from: number; to: number }): number =>
    multi.slice(startIndex(multi, w.from), endIndex(multi, w.to)).filter((x) => x.kind === 'ask').length
  const ids = (w: { from: number; to: number }, n: number, off: number): number[] =>
    multi.slice(startIndex(multi, w.from) + off, startIndex(multi, w.from) + off + n).map((x) => x.id)
  it('top: keeps protected rows, stays within 60', () => {
    const w = { from: multi[80 * 5]!.id, to: multi[95 * 5]!.id }
    const prot = ids(w, 5, 0)
    const next = widenWin(multi, w, 'top', prot)
    const lo = startIndex(multi, next.from); const hi = endIndex(multi, next.to)
    for (const id of prot) { const at = multi.findIndex((x) => x.id === id); expect(at >= lo && at < hi).toBe(true) }
    expect(me(next)).toBeLessThanOrEqual(MAX_MOUNTED_TURNS)
    expect(next.from).not.toBe(w.from)
  })
  it('bottom: keeps protected rows, stays within 60', () => {
    const w = { from: multi[20 * 5]!.id, to: multi[35 * 5]!.id }
    const prot = ids(w, 5, 0)
    const next = widenWin(multi, w, 'bottom', prot)
    const lo = startIndex(multi, next.from); const hi = endIndex(multi, next.to)
    for (const id of prot) { const at = multi.findIndex((x) => x.id === id); expect(at >= lo && at < hi).toBe(true) }
    expect(me(next)).toBeLessThanOrEqual(MAX_MOUNTED_TURNS)
  })
})

describe('widen keeps a protected leading fragment', () => {
  it('bottom widening never advances past a protected row before the first opener', () => {
    const lead = seg(1, 'answer')
    const turns: Seg[] = Array.from({ length: 80 }, (_, i) => [seg(100 + i * 10, 'ask'), ...[1, 2, 3].map((n) => seg(100 + i * 10 + n, 'ask', { midTurn: true }))]).flat()
    const segs: Seg[] = [lead, ...turns]
    const w = { from: 0, to: segs[1 + 15 * 4]!.id }
    const next = widenWin(segs, w, 'bottom', [lead.id])
    expect(next.from).toBe(0)
    const hi = endIndex(segs, next.to)
    expect(hi).toBeGreaterThan(1)
    expect(segs.slice(0, hi).filter((x) => x.kind === 'ask').length).toBeLessThanOrEqual(MAX_MOUNTED_TURNS)
  })
})
