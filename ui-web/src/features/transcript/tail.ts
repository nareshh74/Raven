/* Owns whether the main transcript follows new output to its tail. */

let stuck = true

export const isStuck = (): boolean => stuck

export function setStuck(on: boolean): void {
  stuck = on
}

const corrections = new WeakMap<HTMLElement, number>()
const placed = new WeakMap<HTMLElement, number>()

/* Both #scroll listeners (page and composer) ask this for the same event, so a
   mark outlives the event and is cleared by the frame instead of by the asker. */
function mark(box: HTMLElement, top: number): void {
  corrections.set(box, top)
  placed.set(box, top)
  const clear = (): void => { if (placed.get(box) === top) placed.delete(box) }
  setTimeout(clear, 32)
}

export function correctScroll(box: HTMLElement, top: number): void {
  const clamped = Math.max(0, Math.min(top, box.scrollHeight - box.clientHeight))
  if (clamped === box.scrollTop) return
  mark(box, clamped)
  box.scrollTo({ top: clamped, behavior: 'instant' })
}

export function consumeCorrection(box: HTMLElement): boolean {
  const expected = corrections.get(box)
  corrections.delete(box)
  return expected !== undefined && Math.abs(box.scrollTop - expected) <= 1
}

/* Non-consuming: lets a second #scroll listener classify the same event. */
export function isProgrammatic(box: HTMLElement): boolean {
  const expected = placed.get(box)
  return expected !== undefined && Math.abs(box.scrollTop - expected) <= 1
}

/* A real conversation open: stale reader intent must not cross over. */
export function resetFollow(): void {
  stuck = true
}

export function preserveAnchor(update: () => void): void {
  const box = document.getElementById('scroll')
  if (!box) { update(); return }
  const height = box.scrollHeight
  const top = box.scrollTop
  const bounds = box.getBoundingClientRect()
  const visible = (el: HTMLElement): boolean => {
    const rect = el.getBoundingClientRect()
    return rect.bottom > bounds.top && rect.top < bounds.bottom
  }
  const anchor = [...box.querySelectorAll<HTMLElement>('#stage [data-seg-id], #stage [data-ask], #stage [data-delivered], #stage [data-answer]')].find(visible)
    ?? [...box.querySelectorAll<HTMLElement>('#stage .turn')].find(visible)
  const anchorTop = anchor?.getBoundingClientRect().top
  const attr = ['data-seg-id', 'data-ask', 'data-delivered', 'data-answer'].find((name) => anchor?.hasAttribute(name))
  const value = attr && anchor?.getAttribute(attr)
  const following = stuck
  update()
  /* A reader following the tail (every fresh open) has not scrolled yet, so the
     row "visible" now is just wherever layout left the box: anchoring to it
     would strand them mid-conversation once earlier turns land above. */
  if (following) { down(); return }
  const target = anchor?.isConnected ? anchor : value == null ? null
    : [...box.querySelectorAll(`#stage [${attr}]`)].find((el) => el.getAttribute(attr!) === value)
  const shift = target && anchorTop !== undefined ? target.getBoundingClientRect().top - anchorTop : box.scrollHeight - height
  if (shift) correctScroll(box, top + shift)
}

/* Whether the end of a scroll box is the conversation's end. A Lane Window
   that stops short of the tail ends at a turn, so the box's own bottom is only
   the window's: reaching it must not turn tail-follow on. One predicate for
   every reader of that geometry, because `scrollHeight` is the window's once
   the stage mounts part of the lane (`TranscriptPage`'s `stageRows`). */
export function atConversationEnd(
  box: { scrollHeight: number; scrollTop: number; clientHeight: number },
  winTo: number,
): boolean {
  return !winTo && box.scrollHeight - box.scrollTop - box.clientHeight < 4
}

/* What going down does first: the transcript island (mount.tsx) mounts the
   newest turns here when its Lane Window stops short of them, so the end
   scrolled to is the conversation's rather than the window's. Handed in rather
   than imported: this module is the leaf the session and composer layers sit
   above, and importing the transcript store here would point that dependency
   back up. Not a cycle today -- a layering choice. */
let reachTail: (() => void) | null = null

export function onDown(fn: () => void): void {
  reachTail = fn
}

export function down(): void {
  if (!stuck) return
  reachTail?.()
  const scroll = document.getElementById('scroll')
  /* A smooth scroll restarted by every token delta never reaches the tail. */
  if (scroll) {
    const top = Math.max(0, scroll.scrollHeight - scroll.clientHeight)
    mark(scroll, top)
    scroll.scrollTo({ top: scroll.scrollHeight, behavior: 'instant' })
  }
}

export function _resetForTests(): void {
  stuck = true
}
