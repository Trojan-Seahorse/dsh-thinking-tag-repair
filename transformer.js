/**
 * Streaming repair for reasoning that a gateway leaks into a Chat Completions
 * response's visible text channel as `<thinking>` markup.
 *
 * The harness LLM seam is a block protocol: `block-start`, typed deltas,
 * `block-end`, `usage`, and `finish`. A provider library may start a new block
 * before earlier blocks end, and the OpenAI-completions stream ends all blocks
 * only at the end of the response. This module therefore tracks one state per
 * incoming block index, emits output blocks in first-seen order, and remaps
 * replay metadata to the emitted block list.
 *
 * Only the chunk stream is read; requests and other adapters are untouched.
 *
 * @module dsh-thinking-tag-repair/transformer
 */

const MAX_TAG_LENGTH = '</thinking>'.length

/**
 * Decide whether the start of a content block opens a leaked thinking section.
 * @param {string} text - content accumulated from the start of the block
 * @param {boolean} atEnd - true when no more text will arrive for this block
 * @returns {'wait' | 'open' | 'normal'} `wait` asks the caller for more text
 */
export function classifyOpenPrefix(text, atEnd = false) {
  const t = text.replace(/^\s+/, '').toLowerCase()
  if (t.length === 0) return 'wait'
  if (t.startsWith('<thinking')) {
    const after = t.slice(9)
    if (after.length === 0) return atEnd ? 'open' : 'wait'
    if (after[0] === '>') return 'open'
    if (/\s/.test(after[0])) {
      if (/^\s*>/.test(after)) return 'open'
      if (/^\s+$/.test(after)) return atEnd ? 'open' : 'wait'
      return 'normal'
    }
    // Malformed opener such as `<thinkingThe codex...` (missing `>`).
    return 'open'
  }
  if ('<thinking'.startsWith(t)) return 'wait'
  if (t.startsWith('<think')) {
    const after = t.slice(6)
    if (after.length === 0) return 'wait'
    if (after[0] === '>') return 'open'
    if (/^\s+$/.test(after)) return atEnd ? 'open' : 'wait'
    if (/^\s*>/.test(after)) return 'open'
    return 'normal'
  }
  return 'normal'
}

/**
 * Strip a matched opener from the start of a block.
 * @param {string} text - content that classified as `open`
 * @returns {string} the remaining content
 */
export function stripOpenTag(text) {
  const withGt = /^\s*<(thinking|think)\s*>/i.exec(text)
  if (withGt !== null) return text.slice(withGt[0].length)
  // Tolerate a missing `>` (`<thinkingThe...`), matching the provider behavior.
  const malformed = /^\s*<thinking/i.exec(text)
  if (malformed !== null) return text.slice(malformed[0].length)
  return text
}

/**
 * Index of a trailing suffix that might extend into a closing tag, or -1.
 * Keeps the stream from emitting `</think` before the next delta decides it.
 * @param {string} buffer
 */
function partialCloseSuffixIndex(buffer) {
  const lower = buffer.toLowerCase()
  const from = Math.max(0, buffer.length - MAX_TAG_LENGTH)
  for (let i = from; i < buffer.length; i++) {
    if (buffer[i] !== '<') continue
    const suffix = lower.slice(i)
    if (suffix.length < MAX_TAG_LENGTH
      && ('</thinking>'.startsWith(suffix) || '</think>'.startsWith(suffix))) {
      return i
    }
  }
  return -1
}

/**
 * Split buffered thinking text before its first complete closing tag.
 * @param {string} buffer
 * @returns {{ thinking: string, rest: string, closed: boolean }}
 */
function consumeThinking(buffer) {
  let searchFrom = 0
  while (true) {
    const lower = buffer.toLowerCase()
    const idx = lower.indexOf('</think', searchFrom)
    if (idx === -1) break
    const match = /^<\/think(?:ing)?>/.exec(buffer.slice(idx))
    if (match !== null) {
      return {
        thinking: buffer.slice(0, idx),
        rest: buffer.slice(idx + match[0].length),
        closed: true,
      }
    }
    searchFrom = idx + 1
  }
  const hold = partialCloseSuffixIndex(buffer)
  if (hold !== -1) return { thinking: buffer.slice(0, hold), rest: buffer.slice(hold), closed: false }
  return { thinking: buffer, rest: '', closed: false }
}

/** State of one thinking section that may still contain its closing tag. */
function createThinkingState() {
  return { buffer: '', closed: false }
}

/**
 * Feed text that belongs to an open thinking section.
 * @param {{ buffer: string, closed: boolean }} state
 * @param {string} input
 * @returns {Array<{ type: 'thinking' | 'closed' | 'text', text?: string }>}
 */
export function feedThinking(state, input) {
  const wasClosed = state.closed
  const previousLength = state.buffer.length
  state.buffer += input
  /** @type {Array<{ type: 'thinking' | 'closed' | 'text', text?: string }>} */
  const events = []
  if (!state.closed) {
    const consumed = consumeThinking(state.buffer)
    if (consumed.thinking.length > 0) events.push({ type: 'thinking', text: consumed.thinking })
    state.buffer = consumed.rest
    if (consumed.closed) {
      state.closed = true
      events.push({ type: 'closed' })
    } else {
      return events
    }
  }
  // A model sometimes writes a closing tag in the middle of its thought and
  // keeps thinking. Content before a later close tag therefore stays reasoning;
  // only the text left when the block ends is committed as visible content.
  let searchFrom = wasClosed ? Math.max(0, previousLength - MAX_TAG_LENGTH) : 0
  while (true) {
    const idx = state.buffer.toLowerCase().indexOf('</think', searchFrom)
    if (idx === -1) break
    const match = /^<\/think(?:ing)?>/.exec(state.buffer.slice(idx))
    if (match === null) {
      searchFrom = idx + 1
      continue
    }
    if (idx > 0) events.push({ type: 'thinking', text: state.buffer.slice(0, idx) })
    state.buffer = state.buffer.slice(idx + match[0].length)
    events.push({ type: 'closed' })
    searchFrom = 0
  }
  return events
}

/**
 * Flush an open thinking section at the end of a block or stream.
 * @param {{ buffer: string, closed: boolean }} state
 * @returns {Array<{ type: 'thinking' | 'text', text: string }>}
 */
export function flushThinking(state) {
  /** @type {Array<{ type: 'thinking' | 'text', text: string }>} */
  const events = []
  if (!state.closed) {
    if (state.buffer.length > 0) {
      events.push({ type: 'thinking', text: state.buffer })
      state.buffer = ''
    }
    return events
  }
  for (const event of feedThinking(state, '')) {
    events.push(event)
  }
  const rest = state.buffer.replace(/^\s+/, '')
  state.buffer = ''
  if (rest.length > 0 && !/^<\/think/i.test(rest)) {
    events.push({ type: 'text', text: rest })
  }
  return events
}

/**
 * Wrap an adapter's chunk stream and repair leaked `<thinking>` markup.
 * Input blocks may start before earlier blocks end; each block index keeps its
 * own state. Replay metadata is remapped whenever the emitted block list no
 * longer matches the incoming one.
 * @param {AsyncIterable<any>} source
 * @returns {AsyncIterable<any>}
 */
export async function* repairStream(source) {
  /** @type {any[]} */
  const outs = []
  /** @type {Map<number, any>} */
  const states = new Map()
  /** @type {{ out: any, think: any } | null} */
  let activeThink = null
  let transformed = false
  let inCount = 0

  function createOut(kind, record) {
    const out = { index: outs.length, kind, text: '', started: false, closed: false, block: undefined, record }
    outs.push(out)
    return out
  }

  function* openOut(out) {
    if (out.started) return
    out.started = true
    yield { type: 'block-start', index: out.index, blockType: out.kind }
  }

  function* deltaReasoning(out, text) {
    if (text.length === 0 || out === null || out.closed) return
    yield* openOut(out)
    out.text += text
    yield { type: 'reasoning-delta', index: out.index, text }
  }

  function* deltaText(out, text) {
    if (text.length === 0 || out === null || out.closed) return
    yield* openOut(out)
    out.text += text
    yield { type: 'text-delta', index: out.index, text }
  }

  function* endOut(out) {
    if (out === null || out.closed) return
    yield* openOut(out)
    out.closed = true
    const block = out.kind === 'tool-call'
      ? out.block ?? { type: 'tool-call', id: '', name: '', arguments: '' }
      : out.kind === 'reasoning' ? { type: 'reasoning', text: out.text } : { type: 'text', text: out.text }
    yield { type: 'block-end', index: out.index, block }
  }

  function* applyThinkEvents(st, events) {
    for (const event of events) {
      if (event.type === 'thinking') {
        const out = activeThink !== null ? activeThink.out : st.out
        if (out !== null && out !== undefined && !out.closed) yield* deltaReasoning(out, event.text)
      } else if (event.type === 'closed') {
        // Keep the reasoning output open: another close tag later in the same
        // block means the text between the two tags is still reasoning.
        st.phase = 'post'
      } else if (event.type === 'text') {
        if (st.textOut === null) {
          st.textOut = createOut('text', { kind: 'text', sourceIncoming: st.index, reuseEntry: true })
          yield* openOut(st.textOut)
        }
        yield* deltaText(st.textOut, event.text)
        st.phase = 'text'
      }
    }
  }

  function* flushDormantReasoning() {
    for (const other of states.values()) {
      if (other.kind !== 'reasoning' || other.phase !== 'prefix') continue
      if (other.pending.length === 0 || other.out === null || other.out.closed) continue
      const pending = other.pending
      other.pending = ''
      yield* deltaReasoning(other.out, pending)
    }
  }

  function ensureState(kind, index) {
    let st = states.get(index)
    if (st !== undefined) return st
    inCount = Math.max(inCount, index + 1)
    st = { index, kind, phase: 'prefix', pending: '', out: null, think: null, textOut: null, ended: false }
    if (kind === 'text' && activeThink !== null && !activeThink.think.closed) {
      st.phase = 'thinking'
      st.out = activeThink.out
      st.think = activeThink.think
    } else if (kind === 'reasoning') {
      st.out = createOut('reasoning', { kind: 'reasoning', sourceIncoming: index, reuseEntry: true })
    }
    states.set(index, st)
    return st
  }

  /**
   * Settle a text block that closed its thinking section but has buffered
   * visible text left when the next block starts. Emitting it now keeps the
   * text block ahead of the later block in output order.
   */
  function* settlePostText() {
    for (const st of states.values()) {
      if (st.kind !== 'text' || st.phase !== 'post') continue
      if (st.think === null || !st.think.closed) continue
      if (st.think.buffer.trim().length === 0) continue
      const text = st.think.buffer.replace(/^\s+/, '')
      st.think.buffer = ''
      if (activeThink !== null && activeThink.out === st.out) {
        yield* endOut(activeThink.out)
        activeThink = null
      }
      if (st.textOut === null) {
        st.textOut = createOut('text', { kind: 'text', sourceIncoming: st.index, reuseEntry: true })
        yield* openOut(st.textOut)
      }
      st.phase = 'text'
      yield* deltaText(st.textOut, text)
    }
  }

  /**
   * Settle text blocks that are still waiting on the opening-tag decision when
   * the next block starts. A whitespace-only text block would otherwise lose
   * its place in the output block order to the later block.
   */
  function* settleWaitingText() {
    for (const st of states.values()) {
      if (st.kind !== 'text' || st.phase !== 'prefix' || st.pending.length === 0) continue
      const pending = st.pending
      st.pending = ''
      yield* flushDormantReasoning()
      if (st.textOut === null) {
        st.textOut = createOut('text', { kind: 'text', sourceIncoming: st.index, reuseEntry: true })
        yield* openOut(st.textOut)
      }
      st.phase = 'normal'
      yield* deltaText(st.textOut, pending)
    }
  }

  function* convertText(st, pending) {
    transformed = true
    let target = null
    let absorbedState = null
    for (const other of states.values()) {
      if (other.kind !== 'reasoning' || other === st) continue
      if (other.phase !== 'prefix') continue
      if (other.out === null || other.out.closed || other.out.text.length > 0) continue
      if (other.pending.trim() !== '') continue
      target = other.out
      absorbedState = other
    }
    if (target === null) {
      target = createOut('reasoning', { kind: 'reasoning', sourceIncoming: st.index, converted: true })
      yield* openOut(target)
    } else {
      absorbedState.pending = ''
      absorbedState.phase = 'absorbed'
    }
    const think = createThinkingState()
    st.think = think
    st.out = target
    st.phase = 'thinking'
    activeThink = { out: target, think }
    const rest = stripOpenTag(pending)
    yield* applyThinkEvents(st, feedThinking(think, rest))
  }

  function* reasoningDelta(st, text) {
    if (st.phase === 'prefix') {
      if (st.out === null) {
        st.out = createOut('reasoning', { kind: 'reasoning', sourceIncoming: st.index, reuseEntry: true })
        yield* openOut(st.out)
      }
      st.pending += text
      const verdict = classifyOpenPrefix(st.pending, false)
      if (verdict === 'wait') return
      if (verdict === 'normal') {
        const pending = st.pending
        st.pending = ''
        st.phase = 'normal'
        yield* deltaReasoning(st.out, pending)
        return
      }
      transformed = true
      const rest = stripOpenTag(st.pending)
      st.pending = ''
      st.phase = 'thinking'
      const think = createThinkingState()
      st.think = think
      if (activeThink !== null && activeThink.out !== st.out) {
        yield* endOut(activeThink.out)
      }
      activeThink = { out: st.out, think }
      yield* applyThinkEvents(st, feedThinking(think, rest))
      return
    }
    if (st.phase === 'normal' || st.phase === 'text') {
      yield* deltaReasoning(st.out, text)
      return
    }
    if (st.phase === 'thinking' || st.phase === 'post' || st.phase === 'absorbed') {
      const think = activeThink !== null ? activeThink.think : st.think
      if (think === null) {
        if (st.out !== null && !st.out.closed) yield* deltaReasoning(st.out, text)
        return
      }
      st.think = think
      yield* applyThinkEvents(st, feedThinking(think, text))
    }
  }

  function* textDelta(st, text) {
    if (st.phase === 'prefix') {
      st.pending += text
      const verdict = classifyOpenPrefix(st.pending, false)
      if (verdict === 'wait') return
      if (verdict === 'normal') {
        const pending = st.pending
        st.pending = ''
        yield* flushDormantReasoning()
        if (st.textOut === null) {
          st.textOut = createOut('text', { kind: 'text', sourceIncoming: st.index, reuseEntry: true })
          yield* openOut(st.textOut)
        }
        st.phase = 'normal'
        yield* deltaText(st.textOut, pending)
        return
      }
      const pending = st.pending
      st.pending = ''
      yield* convertText(st, pending)
      return
    }
    if (st.phase === 'normal' || st.phase === 'text') {
      yield* deltaText(st.textOut, text)
      return
    }
    if (st.phase === 'thinking' || st.phase === 'post') {
      const think = activeThink !== null ? activeThink.think : st.think
      if (think === null) {
        if (st.textOut === null) {
          st.textOut = createOut('text', { kind: 'text', sourceIncoming: st.index, reuseEntry: true })
          yield* openOut(st.textOut)
        }
        st.phase = 'text'
        yield* deltaText(st.textOut, text)
        return
      }
      st.think = think
      yield* applyThinkEvents(st, feedThinking(think, text))
    }
  }

  function* finalizeState(st) {
    if (st.kind === 'reasoning') {
      if (st.phase === 'prefix') {
        const verdict = classifyOpenPrefix(st.pending, true)
        if (verdict === 'open') {
          transformed = true
          if (st.out === null) {
            st.out = createOut('reasoning', { kind: 'reasoning', sourceIncoming: st.index, reuseEntry: true })
            yield* openOut(st.out)
          }
          const rest = stripOpenTag(st.pending)
          st.pending = ''
          const think = createThinkingState()
          st.think = think
          st.phase = 'thinking'
          if (activeThink !== null && activeThink.out !== st.out) yield* endOut(activeThink.out)
          activeThink = { out: st.out, think }
          yield* applyThinkEvents(st, feedThinking(think, rest))
        } else {
          if (st.pending.length > 0) {
            if (st.out === null) {
              st.out = createOut('reasoning', { kind: 'reasoning', sourceIncoming: st.index, reuseEntry: true })
              yield* openOut(st.out)
            }
            yield* deltaReasoning(st.out, st.pending)
          }
          st.pending = ''
          st.phase = 'normal'
        }
      }
      if (st.phase === 'normal') {
        if (st.out !== null) yield* endOut(st.out)
      } else if (st.phase === 'thinking' || st.phase === 'post') {
        yield* applyThinkEvents(st, flushThinking(st.think))
        if (activeThink !== null && activeThink.out === st.out && st.think !== null && st.think.closed) {
          yield* endOut(activeThink.out)
          activeThink = null
        }
        if (st.textOut !== null) yield* endOut(st.textOut)
      } else if (st.phase === 'text') {
        if (st.textOut !== null) yield* endOut(st.textOut)
      }
      return
    }
    if (st.kind === 'text') {
      if (st.phase === 'prefix') {
        const verdict = classifyOpenPrefix(st.pending, true)
        if (verdict === 'open') {
          const pending = st.pending
          st.pending = ''
          yield* convertText(st, pending)
        } else {
          yield* flushDormantReasoning()
          if (st.pending.length > 0) {
            if (st.textOut === null) {
              st.textOut = createOut('text', { kind: 'text', sourceIncoming: st.index, reuseEntry: true })
              yield* openOut(st.textOut)
            }
            yield* deltaText(st.textOut, st.pending)
          }
          st.pending = ''
          st.phase = 'normal'
        }
      }
      if (st.phase === 'normal') {
        if (st.textOut !== null) yield* endOut(st.textOut)
      } else if (st.phase === 'thinking' || st.phase === 'post') {
        yield* applyThinkEvents(st, flushThinking(st.think))
        if (activeThink !== null && activeThink.out === st.out) {
          yield* endOut(activeThink.out)
          activeThink = null
        }
        if (st.textOut !== null) yield* endOut(st.textOut)
      } else if (st.phase === 'text') {
        if (st.textOut !== null) yield* endOut(st.textOut)
      }
    }
  }

  for await (const chunk of source) {
    switch (chunk.type) {
      case 'block-start': {
        inCount = Math.max(inCount, chunk.index + 1)
        const kind = chunk.blockType
        if (states.has(chunk.index)) break
        yield* settleWaitingText()
        yield* settlePostText()
        if (activeThink !== null && activeThink.think.closed) {
          yield* endOut(activeThink.out)
          activeThink = null
        }
        if (kind === 'reasoning') {
          states.set(chunk.index, {
            index: chunk.index, kind, phase: 'prefix', pending: '', out: null,
            think: null, textOut: null, ended: false,
          })
        } else if (kind === 'text') {
          const st = {
            index: chunk.index, kind, phase: activeThink !== null ? 'thinking' : 'prefix',
            pending: '', out: activeThink !== null ? activeThink.out : null,
            think: activeThink !== null ? activeThink.think : null, textOut: null, ended: false,
          }
          states.set(chunk.index, st)
        } else if (kind === 'tool-call') {
          const st = {
            index: chunk.index, kind, phase: 'tool', pending: '', out: null,
            think: null, textOut: null, ended: false,
          }
          const out = createOut('tool-call', { kind: 'tool-call', sourceIncoming: chunk.index, reuseEntry: true })
          st.out = out
          states.set(chunk.index, st)
          yield* openOut(out)
        } else {
          states.set(chunk.index, {
            index: chunk.index, kind, phase: 'other', pending: '', out: null,
            think: null, textOut: null, ended: false,
          })
        }
        break
      }
      case 'reasoning-delta': {
        const st = ensureState('reasoning', chunk.index)
        if (st.kind !== 'reasoning') { yield chunk; break }
        yield* reasoningDelta(st, chunk.text)
        break
      }
      case 'text-delta': {
        const st = ensureState('text', chunk.index)
        if (st.kind !== 'text') { yield chunk; break }
        yield* textDelta(st, chunk.text)
        break
      }
      case 'tool-call-delta': {
        const st = ensureState('tool-call', chunk.index)
        if (st.kind !== 'tool-call' || st.out === null) { yield chunk; break }
        yield { ...chunk, index: st.out.index }
        break
      }
      case 'block-end': {
        const st = states.get(chunk.index)
        if (st === undefined) { yield chunk; break }
        if (st.kind === 'tool-call') {
          if (st.out !== null) {
            st.out.block = chunk.block
            yield* endOut(st.out)
          } else {
            yield chunk
          }
          st.ended = true
          break
        }
        if (st.kind === 'reasoning' || st.kind === 'text') {
          yield* finalizeState(st)
          st.ended = true
        } else {
          yield chunk
          st.ended = true
        }
        break
      }
      case 'usage':
        yield chunk
        break
      case 'finish': {
        yield* settleWaitingText()
        yield* settlePostText()
        if (activeThink !== null && activeThink.think.closed) {
          yield* endOut(activeThink.out)
          activeThink = null
        }
        for (const st of states.values()) {
          if (st.ended) continue
          if (st.kind === 'reasoning' || st.kind === 'text') {
            yield* finalizeState(st)
            st.ended = true
          }
        }
        for (const out of outs) {
          if (!out.closed) yield* endOut(out)
        }
        activeThink = null
        let outChunk = chunk
        const records = outs.map(out => out.record)
        const unchanged = !transformed && outs.length === inCount
          && records.every((record, index) => record.reuseEntry === true && record.sourceIncoming === index)
        if (!unchanged) {
          const replay = chunk.replayState
          if (replay === undefined) {
            outChunk = chunk
          } else if (!Array.isArray(replay.blocks) || replay.blocks.length !== inCount) {
            const { replayState: _dropped, ...rest } = chunk
            outChunk = rest
          } else {
            const blocks = records.map((record) => {
              const source = replay.blocks[record.sourceIncoming]
              if (record.kind === 'reasoning') {
                if (record.converted !== true && source !== null && typeof source === 'object' && source.type === 'reasoning') {
                  return { ...source }
                }
                const from = record.signatureFrom === undefined ? undefined : replay.blocks[record.signatureFrom]
                const signature = from !== null && typeof from === 'object' && from.type === 'reasoning'
                  && typeof from.thinkingSignature === 'string'
                  ? from.thinkingSignature
                  : (source !== null && typeof source === 'object' && source.type === 'reasoning'
                    && typeof source.thinkingSignature === 'string' ? source.thinkingSignature : 'reasoning_content')
                return { type: 'reasoning', thinkingSignature: signature }
              }
              if (record.kind === 'text') {
                return source !== null && typeof source === 'object' && source.type === 'text'
                  ? { ...source }
                  : { type: 'text' }
              }
              return source !== null && typeof source === 'object' && source.type === 'tool-call'
                ? { ...source }
                : { type: 'tool-call' }
            })
            outChunk = { ...chunk, replayState: { ...replay, blocks } }
          }
        }
        yield outChunk
        break
      }
      default:
        yield chunk
        break
    }
  }
}
