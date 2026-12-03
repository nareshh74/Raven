/* "Load earlier messages": session.resume serves only the last N rows
   (sessions.resume_tail). This remembers how many rows the page holds and
   whether older ones exist, and re-reads a longer tail on request. The re-read
   asks for the end of the history again, so turns finished since the open are
   in it and nothing is drawn twice. Refused while a turn is live: the repaint
   would drop the streaming row. */
import { turn } from '../../features/composer/mount'
import { renderHistory } from '../../features/transcript/source'
import { current } from '../../lib/session'
import { gateway } from '../../rpc/gateway'

const PAGE = 100

interface Held { id: string; count: number; has: boolean; busy: boolean }
let held: Held = { id: '', count: 0, has: false, busy: false }
const subs = new Set<() => void>()
const set = (h: Held): void => { held = h; subs.forEach((f) => f()) }

export const subscribe = (f: () => void): (() => void) => { subs.add(f); return () => { subs.delete(f) } }
export const snapshot = (): Held => held

export function note(id: string, count: number, has: boolean): void {
  set({ id, count, has, busy: false })
}

export async function loadEarlier(): Promise<void> {
  const h = held
  if (!h.has || h.busy || turn.busy()) return
  set({ ...h, busy: true })
  const scroller = document.getElementById('scroll')
  const was = scroller ? scroller.scrollHeight - scroller.scrollTop : 0
  try {
    const r = await gateway().call('session.resume', { session_id: h.id, before: 1e9, limit: h.count + PAGE })
    if (current() !== h.id || turn.busy()) return set({ ...h, busy: false })
    renderHistory(r.messages || [])
    set({ id: h.id, count: (r.messages || []).length, has: !!r.has_more, busy: false })
    if (scroller) scroller.scrollTop = scroller.scrollHeight - was
  } catch {
    set({ ...h, busy: false })
  }
}
