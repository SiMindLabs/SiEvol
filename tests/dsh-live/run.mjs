import { Context } from '@deepseek-ai/cordis'
import { SessionDataService, ArraySessionData } from '@deepseek-ai/dsh-session-data'
import { checkSessionLog } from '@deepseek-ai/dsh-session'
import { LlmAdapter, attributionHeaders, createUserMessage } from '@deepseek-ai/dsh-llm'
import { defineTool } from '@deepseek-ai/dsh-tools'
import { mkdirSync, mkdtempSync, writeFileSync, readFileSync, appendFileSync } from 'node:fs'
import { randomUUID } from 'node:crypto'
import { fileURLToPath, pathToFileURL } from 'node:url'
import { join } from 'node:path'
import assert from 'node:assert/strict'

// Only the fixed test configuration is readable. Model output never supplies a file name.
const parent = fileURLToPath(new URL('../../local/dsh-live/', import.meta.url))
mkdirSync(parent, { recursive: true, mode: 0o700 })
const out = mkdtempSync(join(parent, 'task-'))
console.log(out)
writeFileSync(join(out, 'settings.json'), JSON.stringify({ colour: 'violet' }))
const log = (file, obj) =>
  appendFileSync(join(out, file + '.jsonl'), JSON.stringify(obj) + '\n', { mode: 0o600 })
// Exercise the default identity section and an actual tool exception on demand.
const exerciseError = process.argv.includes('--error-case')
const model = 'qwen3:latest'
const endpoint = 'http://127.0.0.1:11473/api/chat'
const prompt =
  'First call check_colour with colour blue. If it fails, call read with the exact relative path settings.json (no directory prefix), then call check_colour again with the value from the file. After a pass, reply with the verified colour. Use one tool per step.'
class Memory extends SessionDataService {
  async createData(header, options) {
    const log = checkSessionLog(header.id, header, options.seed ?? [], 0, 'create')
    return new ArraySessionData(log, this)
  }
}
function project(m) {
  if (m.role === 'assistant' && m.content.every((b) => b.type === 'tool-call')) {
    return {
      role: 'assistant',
      content: '',
      tool_calls: m.content.map((b) => ({
        function: { name: b.name, arguments: JSON.parse(b.arguments) },
      })),
    }
  }
  if (m.role === 'system' && m.content.every((b) => b.type === 'text'))
    return { role: 'system', content: m.content.map((b) => b.text).join('\n\n') }
  assert.equal(m.content.length, 1)
  assert.equal(m.content[0].type, 'text')
  const prefix = m.role === 'tool' && m.isError ? '[tool_error] ' : ''
  return { role: m.role, content: prefix + m.content[0].text }
}
let n = 0
class Local extends LlmAdapter {
  async *stream(opts) {
    if (++n > 6) throw Error('call limit')
    assert.equal(opts.system, undefined)
    const { messages, tools } = opts
    log('adapter', { n, messages, tools })
    const body = JSON.stringify({
      model,
      stream: false,
      think: false,
      keep_alive: '1m',
      options: { temperature: 0, num_ctx: 4096, num_predict: 192 },
      messages: messages.map(project),
      tools: tools.map((t) => ({ type: 'function', function: t })),
    })
    const req = new Request(endpoint, {
      method: 'POST',
      redirect: 'error',
      body,
      headers: { ...attributionHeaders(), 'content-type': 'application/json' },
      signal: AbortSignal.any([opts.signal, AbortSignal.timeout(90000)].filter(Boolean)),
    })
    const sent = await req.clone().json()
    log('http', { n, messages: sent.messages, tools: sent.tools })
    console.log(
      'call',
      n,
      model,
      sent.messages.map((m) => m.role),
    )
    const response = await fetch(req)
    if (!response.ok) throw Error('ollama ' + response.status)
    const reply = await response.json()
    assert.equal(reply.done, true)
    const msg = reply.message
    log('answer', { n, message: msg, done_reason: reply.done_reason })
    let index = 0
    if (msg.content) {
      yield { type: 'block-start', index, blockType: 'text' }
      yield { type: 'text-delta', index, text: msg.content }
      yield { type: 'block-end', index, block: { type: 'text', text: msg.content } }
      index++
    }
    for (const call of msg.tool_calls ?? []) {
      const id = randomUUID(),
        { name, arguments: args } = call.function
      yield { type: 'block-start', index, blockType: 'tool-call' }
      yield { type: 'tool-call-delta', index, id, name, argumentsDelta: JSON.stringify(args) }
      yield {
        type: 'block-end',
        index,
        block: { type: 'tool-call', id, name, arguments: JSON.stringify(args) },
      }
      index++
    }
    yield { type: 'finish', reason: { kind: msg.tool_calls?.length ? 'tool-calls' : 'stop' } }
  }
}
const pluginTest = new URL(import.meta.url).search === '?plugin-test'
const root = new Context()
let handle
try {
  for (const name of [
    'session-store',
    'session-projection',
    'llm',
    'system-prompt',
    'tools',
    'tool-registry-native',
    'agent',
  ]) {
    const plugin = await import('@deepseek-ai/dsh-' + name)
    await root.plugin(plugin.default ?? plugin)
  }
  await root.plugin(Memory)
  await root.plugin((await import('@deepseek-ai/dsh-agent-loop')).default)
  if (pluginTest) {
    process.env.DSH_HOME = out
    await root.plugin((await import('@deepseek-ai/dsh-commands')).default)
    await root.plugin(await import(pathToFileURL(process.env.SIEVOL_PLUGIN_ENTRY)))
  }
  root.llm.registerAdapter(['ollama'], new Local())
  const output = { schema: { type: 'string' }, render: (_, text) => [{ type: 'text', text }] }
  root.tools.register(
    defineTool({
      name: 'read',
      description: 'Read the sole local settings file. Use exactly the relative path settings.json.',
      parameters: {
        path: {
          type: 'string',
          required: true,
          description: 'Must be settings.json without any prefix',
        },
      },
      output,
      async execute(args) {
        if (args.path !== 'settings.json') throw Error('Only relative settings.json is allowed')
        return readFileSync(join(out, 'settings.json'), 'utf8')
      },
    }),
  )
  root.tools.register(
    defineTool({
      name: 'check_colour',
      description: 'Check whether the supplied colour matches the local settings. Returns PASS or FAIL.',
      parameters: { colour: { type: 'string', required: true } },
      output,
      async execute(args) {
        const config = JSON.parse(readFileSync(join(out, 'settings.json'), 'utf8'))
        if (exerciseError && args.colour === 'blue') throw Error('FAIL')
        return args.colour === config.colour ? 'PASS' : 'FAIL'
      },
    }),
  )
  root.systemPrompt.section({
    name: 'verification',
    complete: !exerciseError,
    order: 10,
    text: 'Follow the requested sequence exactly. For tool steps, respond with the tool call only. No explanations.',
  })
  handle = await root.agents.create({
    sessionId: 'verification-' + randomUUID(),
    agentOptions: { provider: 'ollama', model },
  })
  handle.agent.followup(
    createUserMessage({ source: { kind: 'user' }, content: [{ type: 'text', text: prompt }] }),
  )
  await handle.agent.whenIdle()
  const events = await handle.agent.session.readonlyView().readEvents()
  for (const e of events) log('session', e)
  console.log('end', events.at(-1)?.data?.reason?.kind)
  assert.equal(events.at(-1)?.data?.reason?.kind, 'completed')
  assert(n > 0 && n <= 6 && events.some((e) => e.type === 'tool/result'))
  if (pluginTest) {
    const command = async (input, kind = 'success') => {
      const { result } = await root.commands.execute(handle.agent, input, [], new AbortController().signal)
      assert.equal(result.kind, kind, result.text)
      return result.text
    }
    const seq = events.filter(e => e.type === 'assistant/message')[1].seq
    const check = await command('/sievol check')
    assert.match(check, /DSH 实时调用/)
    assert.doesNotMatch(check, /缺少独立请求核对|即使获批也无法导出/)
    const card = await command('/sievol review ' + seq)
    assert.match(card, /sievol policy allow read/)
    const approve = card.match(/\/sievol review \d+ approve [0-9a-f]{12}/)
    assert(approve, card)
    await command(approve[0])
    const write = '/sievol export ' + seq
    assert.match(await command(write, 'error'), /任务策略/)
    await command('/sievol policy allow check_colour')
    assert.match(await command(write, 'error'), /policy_veto/)
    await command('/sievol policy clear')
    assert.match(await command(write, 'error'), /任务策略/)
    await command('/sievol policy allow read')
    assert.match(await command('/sievol check'), /可构造 1 项/)
    const exported = await command(write)
    assert.match(exported, /已导出决策/)
    const file = exported.match(/\.sievol\/exports\/[a-f0-9]+-\d+\.jsonl/)[0]
    const row = JSON.parse(readFileSync(join(out, file), 'utf8'))
    assert.equal(row.completion[0].tool_calls[0].function.name, 'read')
    const sent = JSON.parse(readFileSync(join(out, 'http.jsonl'), 'utf8').split('\n')[1])
    assert.deepEqual(row.tools, sent.tools)
    assert.equal(row.prompt[0].content, sent.messages[0].content)
    if (exerciseError) assert.equal(row.prompt.at(-1).is_error, true)
    console.log('Live DSH capture and export passed')
  }
} finally {
  await handle?.dispose()
  await root.fiber.dispose()
}
