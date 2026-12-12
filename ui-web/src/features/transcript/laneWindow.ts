/* The Lane Window: which stretch of a lane's turns is mounted.
 *
 * The store keeps every segment of a conversation; the stage draws only the
 * stretch between the segments named by the lane's `winFrom` and `winTo`, so a
 * long conversation costs the stage what a screenful of turns costs. The stretch
 * is counted in turns and always cut at a segment that opens one, because
 * `stageRows` gathers what lies between two openings into one card and a cut
 * anywhere else would split it. Both ends are ids rather than indexes, so turns
 * appended at the tail move neither; `from` 0 is the start of the lane, leading
 * notes included, and `to` 0 is its tail, the newest turn included.
 */

import type { AskData, DeliveredData, Seg } from './types'

/* What a freshly opened conversation mounts (and a jump, from the turn it lands
   on), how many more an edge brings in, and how far past the first a window may
   grow before the tail takes it back. */
export const TAIL_TURNS = 20
export const WIDEN_TURNS = 20
export const TRIM_SLACK = 20
export const MAX_MOUNTED_TURNS = 60

/* `to` is exclusive: the opening of the first turn left out. */
export interface Win { from: number; to: number }

/** Where a turn begins: a question someone asked, or a delegated result
 *  re-entering, which opens one with no question typed. A message merged into
 *  the running turn opens nothing. */
export const opens = (seg: Seg): seg is AskData | DeliveredData =>
  (seg.kind === 'ask' && !seg.midTurn) || seg.kind === 'sdlv'

/** The index the mounted stretch starts at. An id the lane no longer holds
 *  mounts from the start rather than hiding what the window cannot place. */
export function startIndex(segs: readonly Seg[], from: number): number {
  if (!from) return 0
  return Math.max(0, segs.findIndex((seg) => seg.id === from))
}

/** The index the mounted stretch stops before; the lane's length for the tail,
 *  and for an id the lane no longer holds. */
export function endIndex(segs: readonly Seg[], to: number): number {
  if (!to) return segs.length
  const at = segs.findIndex((seg) => seg.id === to)
  return at < 0 ? segs.length : at
}

function openings(segs: readonly Seg[]): number[] {
  const at: number[] = []
  segs.forEach((seg, i) => { if (opens(seg)) at.push(i) })
  return at
}

/** The window holding the last `turns` turns, or the whole lane when it
 *  holds no more than that. Counted in mounted `.turn.me` nodes, but always
 *  keeps the last opener so an oversized final turn still mounts. */
export function tailFrom(segs: readonly Seg[], turns: number): number {
  const at = openings(segs)
  if (at.length <= turns && mountedMe(segs, 0, segs.length) <= turns) return 0
  let k = at.length - 1
  while (k > 0 && mountedMe(segs, at[k - 1]!, segs.length) <= turns) k -= 1
  return k <= 0 ? 0 : segs[at[k]!]!.id
}

/** `.turn.me` nodes in `[start, end)`. */
export function mountedMe(segs: readonly Seg[], start: number, end: number): number {
  let n = 0
  for (let i = start; i < end; i += 1) if (isMe(segs[i]!)) n += 1
  return n
}

/** The start `turns` turns earlier than `from`. */
export function widenFrom(segs: readonly Seg[], from: number, turns: number): number {
  const start = startIndex(segs, from)
  const at = openings(segs).filter((i) => i < start)
  return at.length > turns ? segs[at[at.length - turns]!]!.id : 0
}

/** The end `turns` turns later than `to`. */
export function widenTo(segs: readonly Seg[], to: number, turns: number): number {
  if (!to) return 0
  const end = endIndex(segs, to)
  const at = openings(segs).filter((i) => i >= end)
  return at.length > turns ? segs[at[turns]!]!.id : 0
}

/** A node the stage draws as `.turn.me`: a question (mid-turn ones included) or a
 *  delegated result. Only `opens` segments may start a window; every one counts
 *  toward the mounted budget. */
export const isMe = (seg: Seg): boolean => seg.kind === 'ask' || seg.kind === 'sdlv'

/** Clamp a window to at most `maxTurns` mounted `.turn.me` nodes, cutting only at
 *  openings and preserving either its head or its tail boundary. */
export function clampWin(
  segs: readonly Seg[],
  win: Win,
  keep: 'head' | 'tail' = 'tail',
  maxTurns = MAX_MOUNTED_TURNS,
): Win {
  const pm: number[] = [0]
  for (const seg of segs) pm.push(pm[pm.length - 1]! + (isMe(seg) ? 1 : 0))
  if (pm[segs.length]! <= maxTurns) return win
  const curStart = startIndex(segs, win.from)
  const curEnd = endIndex(segs, win.to)
  if (pm[curEnd]! - pm[curStart]! <= maxTurns) return win
  const all = openings(segs)
  const rawFrom = all.findIndex((i) => i >= curStart)
  const fromK = rawFrom < 0 ? all.length : rawFrom
  const rawTo = all.findIndex((i) => i >= curEnd)
  const toK = rawTo < 0 ? all.length : rawTo
  if (keep === 'head') {
    let nextToK = toK
    while (nextToK > fromK + 1 && pm[nextToK < all.length ? all[nextToK]! : segs.length]! - pm[curStart]! > maxTurns) nextToK -= 1
    return {
      from: win.from,
      to: nextToK >= all.length ? 0 : segs[all[nextToK]!]!.id,
    }
  }
  let nextFromK = fromK
  while (nextFromK < toK - 1 && pm[curEnd]! - pm[all[nextFromK]!]! > maxTurns) nextFromK += 1
  return {
    from: nextFromK <= 0 ? 0 : segs[all[nextFromK]!]!.id,
    to: win.to,
  }
}

/** The window that mounts segment `id`: unchanged when it already does. Else
 *  `turns` turns from the one holding it -- a segment before the first opening
 *  counts as the first turn's -- joined to the window when the two meet, so a
 *  jump a few turns past either end grows the window rather than replacing it. */
export function revealWin(segs: readonly Seg[], win: Win, id: number, turns: number): Win {
  const idx = segs.findIndex((seg) => seg.id === id)
  const start = startIndex(segs, win.from)
  const end = endIndex(segs, win.to)
  if (idx < 0 || (idx >= start && idx < end)) return clampWin(segs, win, 'tail')
  const at = openings(segs)
  const span = Math.min(turns, MAX_MOUNTED_TURNS)
  const k = Math.max(0, at.filter((i) => i <= idx).length - 1)
  const from = at.length && at[k]! <= idx ? segs[at[k]!]!.id : 0
  const to = k + span < at.length ? segs[at[k + span]!]!.id : 0
  if (idx < start) {
    const next = endIndex(segs, to) >= start ? { from, to: win.to } : { from, to }
    return clampWin(segs, next, 'head')
  }
  const next = startIndex(segs, from) <= end ? { from: win.from, to } : { from, to }
  return clampWin(segs, next, 'tail')
}

/** How many turns the window mounts. */
export function mountedTurns(segs: readonly Seg[], win: Win): number {
  const start = startIndex(segs, win.from)
  const end = endIndex(segs, win.to)
  return openings(segs).filter((i) => i >= start && i < end).length
}

/** Widen toward demand and trim the opposite edge under a strict MAX_MOUNTED_TURNS
 *  hard cap. Protected ids may name any segment in a turn, not only its opener;
 *  visible protected turns are kept by shrinking the widening step rather than
 *  exceeding MAX_MOUNTED_TURNS. */
export function widenWin(segs: readonly Seg[], win: Win, side: 'top' | 'bottom', protectedIds: readonly number[] = []): Win {
  if (side === 'top' ? !win.from : !win.to) return win
  const all = openings(segs)
  if (all.length <= MAX_MOUNTED_TURNS) {
    return side === 'top'
      ? clampWin(segs, { from: widenFrom(segs, win.from, WIDEN_TURNS), to: win.to }, 'head')
      : clampWin(segs, { from: win.from, to: widenTo(segs, win.to, WIDEN_TURNS) }, 'tail')
  }
  const curStart = startIndex(segs, win.from)
  const curEnd = endIndex(segs, win.to)
  const curFromK = all.findIndex((i) => i >= curStart)
  const fromK = curFromK < 0 ? all.length : curFromK
  const curToK = all.findIndex((i) => i >= curEnd)
  const toK = curToK < 0 ? all.length : curToK

  const turnOf = (idx: number): number => {
    let k = -1
    for (let t = 0; t < all.length; t += 1) {
      if (all[t]! <= idx) k = t
      else break
    }
    return k
  }

  let protMin = Infinity
  let protMax = -1
  if (protectedIds.length) {
    const protSet = new Set(protectedIds)
    for (let i = curStart; i < curEnd; i += 1) {
      if (!protSet.has(segs[i]!.id)) continue
      const k = turnOf(i)
      if (k >= fromK && k < toK) {
        if (k < protMin) protMin = k
        if (k > protMax) protMax = k
      }
    }
  }

  let nextFromK = fromK
  let nextToK = toK
  if (side === 'top') {
    const desiredFromK = Math.max(0, fromK - WIDEN_TURNS)
    // Trim offscreen tail first, never past the last protected turn; if that
    // cannot keep <= MAX_MOUNTED_TURNS, reduce the upward widening step.
    const minToK = protMax >= 0 ? Math.min(all.length, protMax + 1) : 0
    const boundedFromK = Math.max(desiredFromK, minToK - MAX_MOUNTED_TURNS)
    nextFromK = Math.min(fromK, Math.max(0, boundedFromK))
    nextToK = Math.min(toK, nextFromK + MAX_MOUNTED_TURNS)
  } else {
    const desiredToK = Math.min(all.length, toK + WIDEN_TURNS)
    // Trim offscreen head first, never past the first protected turn; if that
    // cannot keep <= MAX_MOUNTED_TURNS, reduce the downward widening step.
    const maxFromK = protMin < Infinity ? protMin : all.length
    const boundedToK = Math.min(desiredToK, maxFromK + MAX_MOUNTED_TURNS)
    nextToK = Math.max(toK, Math.min(all.length, boundedToK))
    nextFromK = Math.max(fromK, nextToK - MAX_MOUNTED_TURNS)
  }

  return clampWin(segs, {
    from: nextFromK <= 0 ? 0 : segs[all[nextFromK]!]!.id,
    to: nextToK >= all.length ? 0 : segs[all[nextToK]!]!.id,
  }, side === 'top' ? 'head' : 'tail')
}
