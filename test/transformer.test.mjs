import test from 'node:test'
import assert from 'node:assert/strict'
import { apply } from '../index.js'
import { classifyOpenPrefix, repairStream, stripOpenTag } from '../transformer.js'

function splitDeltas(text, size = 5) {
  const out = []
  for (let i = 0; i < text.length; i += size) out.push(text.slice(i, i + size))
  return out
}

/**
 * Build an adapter-shaped chunk stream from block descriptions.
 * Each block: { type: 'reasoning'|'text', text, deltas? } or { type: 'tool-call' }.
 */
function build(blocks, { replayState = true } = {}) {
  const chunks = []
  const ends = []
  const replayBlocks = []
  let index = 0
  for (const block of blocks) {
    const idx = index++
    if (block.type === 'reasoning') {
      chunks.push({ type: 'block-start', index: idx, blockType: 'reasoning' })
      for (const delta of block.deltas ?? splitDeltas(block.text, block.chunkSize ?? 5)) {
        chunks.push({ type: 'reasoning-delta', index: idx, text: delta })
      }
      ends.push({ type: 'block-end', index: idx, block: { type: 'reasoning', text: block.text } })
      replayBlocks.push({
        type: 'reasoning',
        ...(block.signature === null ? {} : { thinkingSignature: block.signature ?? 'reasoning_content' }),
      })
    } else if (block.type === 'text') {
      chunks.push({ type: 'block-start', index: idx, blockType: 'text' })
      for (const delta of block.deltas ?? splitDeltas(block.text, block.chunkSize ?? 5)) {
        chunks.push({ type: 'text-delta', index: idx, text: delta })
      }
      ends.push({ type: 'block-end', index: idx, block: { type: 'text', text: block.text } })
      replayBlocks.push({ type: 'text' })
    } else if (block.type === 'tool-call') {
      const id = `call_${idx}`
      const args = block.arguments ?? '{}'
      chunks.push({ type: 'block-start', index: idx, blockType: 'tool-call' })
      chunks.push({ type: 'tool-call-delta', index: idx, id, name: 'tool', argumentsDelta: args })
      ends.push({ type: 'block-end', index: idx, block: { type: 'tool-call', id, name: 'tool', arguments: args } })
      replayBlocks.push({ type: 'tool-call' })
    } else {
      throw new Error(`unknown block type ${block.type}`)
    }
  }
  chunks.push(...ends)
  chunks.push({ type: 'usage', usage: { inputTokens: 1, outputTokens: 2 } })
  chunks.push({
    type: 'finish',
    reason: { kind: 'tool-calls' },
    ...(replayState ? { replayState: { response: { kind: 'pi-ai', version: 2 }, blocks: replayBlocks } } : {}),
  })
  return chunks
}

/** Fold chunks back into blocks while enforcing the stream protocol. */
function assemble(chunks) {
  const blocks = new Map()
  for (const chunk of chunks) {
    if (chunk.type === 'block-start') {
      assert.equal(chunk.index, blocks.size, 'block indexes must be contiguous')
      blocks.set(chunk.index, { kind: chunk.blockType, text: '', args: '', ended: false })
    } else if (chunk.type === 'text-delta') {
      const block = blocks.get(chunk.index)
      assert.equal(block.kind, 'text')
      block.text += chunk.text
    } else if (chunk.type === 'reasoning-delta') {
      const block = blocks.get(chunk.index)
      assert.equal(block.kind, 'reasoning')
      block.text += chunk.text
    } else if (chunk.type === 'tool-call-delta') {
      const block = blocks.get(chunk.index)
      assert.equal(block.kind, 'tool-call')
      block.args += chunk.argumentsDelta
    } else if (chunk.type === 'block-end') {
      const block = blocks.get(chunk.index)
      assert.equal(block.ended, false)
      block.ended = true
      if (block.kind === 'tool-call') assert.equal(block.args, chunk.block.arguments)
      else assert.equal(block.text, chunk.block.text, 'block-end payload must equal streamed text')
    }
  }
  for (const [index, block] of blocks) assert.equal(block.ended, true, `block ${index} was not closed`)
  return {
    blocks: [...blocks.values()].map(block => ({ kind: block.kind, text: block.text, args: block.args })),
    finish: chunks.find(chunk => chunk.type === 'finish'),
    chunks,
  }
}

async function collect(chunks) {
  const source = (async function* () { for (const chunk of chunks) yield chunk })()
  const out = []
  for await (const chunk of repairStream(source)) out.push(chunk)
  return out
}

function texts(blocks) {
  return blocks.map(block => block.kind === 'tool-call' ? 'tool-call' : `${block.kind}:${block.text}`)
}

test('passes a normal response through unchanged', async () => {
  const input = build([
    { type: 'reasoning', text: 'We need answer.' },
    { type: 'text', text: 'Hello there.' },
    { type: 'tool-call' },
  ])
  const { blocks, finish } = assemble(await collect(input))
  assert.deepEqual(texts(blocks), ['reasoning:We need answer.', 'text:Hello there.', 'tool-call'])
  assert.deepEqual(finish.replayState, input.at(-1).replayState)
})

test('merges whitespace reasoning with a leaked thinking text block', async () => {
  const input = build([
    { type: 'reasoning', text: ' ' },
    { type: 'text', text: '<thinking>Observe assets.</thinking>', chunkSize: 4 },
    { type: 'tool-call' },
  ])
  const { blocks, finish } = assemble(await collect(input))
  assert.deepEqual(texts(blocks), ['reasoning:Observe assets.', 'tool-call'])
  assert.deepEqual(finish.replayState.blocks, [
    { type: 'reasoning', thinkingSignature: 'reasoning_content' },
    { type: 'tool-call' },
  ])
})

test('keeps leaked thinking without a closing tag as reasoning', async () => {
  const input = build([
    { type: 'reasoning', text: ' ' },
    { type: 'text', text: '<thinking>line1\nline2', chunkSize: 3 },
    { type: 'tool-call' },
  ])
  assert.deepEqual(texts(assemble(await collect(input)).blocks), ['reasoning:line1\nline2', 'tool-call'])
})

test('tolerates a malformed opening tag without >', async () => {
  const input = build([
    { type: 'reasoning', text: ' ' },
    { type: 'text', text: '<thinkingThe codex is here.</thinking>', chunkSize: 6 },
    { type: 'tool-call' },
  ])
  assert.deepEqual(texts(assemble(await collect(input)).blocks), ['reasoning:The codex is here.', 'tool-call'])
})

test('strips repeated closing tags', async () => {
  const input = build([
    { type: 'reasoning', text: ' ' },
    { type: 'text', text: '<thinking>abc</thinking></thinking>', chunkSize: 4 },
    { type: 'tool-call' },
  ])
  assert.deepEqual(texts(assemble(await collect(input)).blocks), ['reasoning:abc', 'tool-call'])
})

test('keeps visible text that follows the closing tag', async () => {
  const input = build([
    { type: 'reasoning', text: ' ' },
    { type: 'text', text: '<thinking>think</thinking>\nanswer', chunkSize: 3 },
    { type: 'tool-call' },
  ])
  assert.deepEqual(texts(assemble(await collect(input)).blocks), ['reasoning:think', 'text:answer', 'tool-call'])
})

test('treats content between repeated close tags as reasoning', async () => {
  const input = build([
    { type: 'reasoning', text: ' ' },
    { type: 'text', text: '<thinking>Part A</thinking>\n\nPart B</thinking>', chunkSize: 5 },
    { type: 'tool-call' },
  ])
  const { blocks, finish } = assemble(await collect(input))
  assert.deepEqual(texts(blocks), ['reasoning:Part A\n\nPart B', 'tool-call'])
  assert.deepEqual(finish.replayState.blocks, [
    { type: 'reasoning', thinkingSignature: 'reasoning_content' },
    { type: 'tool-call' },
  ])
})

test('also recognizes the short think opener', async () => {
  const input = build([
    { type: 'reasoning', text: ' ' },
    { type: 'text', text: '<think>short thought</think>', chunkSize: 4 },
    { type: 'tool-call' },
  ])
  assert.deepEqual(texts(assemble(await collect(input)).blocks), ['reasoning:short thought', 'tool-call'])
})

test('repairs a leaked text block when no reasoning block was streamed', async () => {
  const input = build([
    { type: 'text', text: '<thinking>only think</thinking>\n', chunkSize: 4 },
    { type: 'tool-call' },
  ])
  const { blocks, finish } = assemble(await collect(input))
  assert.deepEqual(texts(blocks), ['reasoning:only think', 'tool-call'])
  assert.deepEqual(finish.replayState.blocks, [
    { type: 'reasoning', thinkingSignature: 'reasoning_content' },
    { type: 'tool-call' },
  ])
})

test('merges a reasoning/content split back into one reasoning block', async () => {
  const input = build([
    { type: 'reasoning', text: '<thinking>Part A ', chunkSize: 3 },
    { type: 'text', text: 'Part B</thinking>', chunkSize: 3 },
    { type: 'tool-call' },
  ])
  const { blocks, finish } = assemble(await collect(input))
  assert.deepEqual(texts(blocks), ['reasoning:Part A Part B', 'tool-call'])
  assert.deepEqual(finish.replayState.blocks, [
    { type: 'reasoning', thinkingSignature: 'reasoning_content' },
    { type: 'tool-call' },
  ])
})

test('keeps an answer that follows a cross-channel thinking close', async () => {
  const input = build([
    { type: 'reasoning', text: '<thinking>Part A', chunkSize: 4 },
    { type: 'text', text: 'Part B</thinking>\nFinal answer', chunkSize: 4 },
    { type: 'tool-call' },
  ])
  const { blocks, finish } = assemble(await collect(input))
  assert.deepEqual(texts(blocks), ['reasoning:Part APart B', 'text:Final answer', 'tool-call'])
  assert.deepEqual(finish.replayState.blocks, [
    { type: 'reasoning', thinkingSignature: 'reasoning_content' },
    { type: 'text' },
    { type: 'tool-call' },
  ])
})

test('handles tags split across streaming deltas', async () => {
  const input = build([
    { type: 'reasoning', text: ' ' },
    { type: 'text', text: '', deltas: ['<thinking', '>Split ', '</think', 'ing> tail'] },
    { type: 'tool-call' },
  ])
  // The block-end payload is re-synthesized from repaired deltas.
  input.find(chunk => chunk.type === 'block-end' && chunk.index === 1).block = { type: 'text', text: '<thinking>Split </thinking> tail' }
  assert.deepEqual(texts(assemble(await collect(input)).blocks), ['reasoning:Split ', 'text:tail', 'tool-call'])
})

test('leaves normal text beginning with <think untouched', async () => {
  const input = build([
    { type: 'reasoning', text: ' ' },
    { type: 'text', text: '<think tanks are cool', chunkSize: 5 },
    { type: 'tool-call' },
  ])
  assert.deepEqual(texts(assemble(await collect(input)).blocks), ['reasoning: ', 'text:<think tanks are cool', 'tool-call'])
})

test('leaves inline tags in the middle of text untouched', async () => {
  const input = build([
    { type: 'reasoning', text: ' ' },
    { type: 'text', text: 'Use <thinking> to wrap thoughts.', chunkSize: 5 },
    { type: 'tool-call' },
  ])
  assert.deepEqual(texts(assemble(await collect(input)).blocks), ['reasoning: ', 'text:Use <thinking> to wrap thoughts.', 'tool-call'])
})

test('strips an opener and closer inside the reasoning channel', async () => {
  const input = build([
    { type: 'reasoning', text: '<thinking>reasoned</thinking>', chunkSize: 4 },
    { type: 'text', text: 'Answer' },
  ])
  assert.deepEqual(texts(assemble(await collect(input)).blocks), ['reasoning:reasoned', 'text:Answer'])
})

test('omits replayState when the stream had none', async () => {
  const input = build([
    { type: 'reasoning', text: ' ' },
    { type: 'text', text: '<thinking>abc</thinking>' },
    { type: 'tool-call' },
  ], { replayState: false })
  const { blocks, finish } = assemble(await collect(input))
  assert.deepEqual(texts(blocks), ['reasoning:abc', 'tool-call'])
  assert.equal(finish.replayState, undefined)
})

test('classifies open-tag prefixes', () => {
  assert.equal(classifyOpenPrefix('<thin'), 'wait')
  assert.equal(classifyOpenPrefix('<thinking'), 'wait')
  assert.equal(classifyOpenPrefix('<thinking>', true), 'open')
  assert.equal(classifyOpenPrefix('<thinkingThe', true), 'open')
  assert.equal(classifyOpenPrefix('<think tanks', true), 'normal')
  assert.equal(classifyOpenPrefix('<think>', true), 'open')
  assert.equal(classifyOpenPrefix('<think >short', true), 'open')
  assert.equal(classifyOpenPrefix('<thinki', false), 'wait')
  assert.equal(classifyOpenPrefix('   ', false), 'wait')
  assert.equal(stripOpenTag('  <thinking>The rest'), 'The rest')
  assert.equal(stripOpenTag('<thinkingThe rest'), 'The rest')
  assert.equal(stripOpenTag('<think>short'), 'short')
})

test('the plugin listener filters by provider and model', () => {
  const listeners = new Map()
  apply({ on(event, handler) { listeners.set(event, handler) } }, { providers: ['vpcc'], models: ['m1'] })
  const handler = listeners.get('llm/stream')
  assert.equal(typeof handler, 'function')
  const marker = { marker: true }
  let nextCalled = 0
  const next = () => { nextCalled++; return marker }
  assert.equal(handler({ provider: 'other', model: 'm1' }, next), marker)
  assert.equal(handler({ provider: 'vpcc', model: 'other' }, next), marker)
  assert.equal(nextCalled, 2)
  const stream = handler({ provider: 'vpcc', model: 'm1' }, next)
  assert.notEqual(stream, marker)
  assert.equal(typeof stream[Symbol.asyncIterator], 'function')
  assert.equal(nextCalled, 3)
})
