import { repairStream } from './transformer.js'

/**
 * Repair reasoning that a custom provider leaks into visible text as
 * `<thinking>` markup before the harness assembles the assistant message.
 *
 * @module dsh-thinking-tag-repair
 */

/** Cordis plugin name used by Loader diagnostics. */
export const name = 'llm-thinking-tag-repair'

/** Services whose model stream this plugin repairs. */
export const inject = ['llm']

/**
 * Normalize a provider/model allowlist from configuration.
 * @param {unknown} value
 * @returns {Set<string> | null} `null` means every provider or model.
 */
function allowlist(value) {
  if (value === undefined || value === null) return null
  const items = Array.isArray(value) ? value : [value]
  const set = new Set()
  for (const item of items) {
    if (typeof item === 'string' && item.length > 0) set.add(item)
  }
  return set.size === 0 ? null : set
}

/**
 * Install the `llm/stream` waterfall listener.
 * @param {any} ctx - plugin context
 * @param {{ providers?: string | string[], models?: string | string[] }} [config]
 */
export function apply(ctx, config = {}) {
  const providers = allowlist(config.providers)
  const models = allowlist(config.models)
  ctx.on('llm/stream', (options, next) => {
    if (providers !== null && !providers.has(options.provider)) return next()
    if (models !== null && !models.has(options.model)) return next()
    return repairStream(next())
  })
}
