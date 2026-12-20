// Offline audit of the bounded test runner only. Never derive capture digests from replay.
import { execFileSync } from 'node:child_process'
import { createHash } from 'node:crypto'
import { readFileSync, writeFileSync } from 'node:fs'
import { join, resolve } from 'node:path'
import { isDeepStrictEqual } from 'node:util'

const digest = (value) => 'sha256:' + createHash('sha256').update(JSON.stringify(value)).digest('hex')
function check(ok, field) {
  if (!ok) throw Error('Capture mismatch: ' + field)
}

function verifyMessage(dsh, wire, where, limits) {
  const { role, content } = dsh
  check(content.length > 0 && role === wire.role, where)
  if (content.length !== 1 && role !== 'system') limits.add('multiple_blocks')
  if (content.every((b) => b.type === 'text')) {
    check(
      content.every((b) => typeof b.text === 'string' && Object.keys(b).length === 2),
      where,
    )
    let text = content.map((b) => b.text).join('\n\n')
    if (role === 'tool' && dsh.isError) {
      if (wire.content === text) limits.add('tool_error_flag')
      else text = '[tool_error] ' + text
    }
    check(isDeepStrictEqual(wire, { role, content: text }), where)
  } else {
    check(role === 'assistant' && content.every((b) => b.type === 'tool-call'), where)
    check(isDeepStrictEqual(Object.keys(wire).sort(), ['content', 'role', 'tool_calls']), where)
    check(wire.content === '' && wire.tool_calls?.length === content.length, where)
    for (const [i, b] of content.entries()) {
      const fn = wire.tool_calls[i].function
      check(
        isDeepStrictEqual(wire.tool_calls[i], { function: { name: b.name, arguments: fn.arguments } }),
        where,
      )
      check(fn.name === b.name && JSON.stringify(fn.arguments) === b.arguments, where)
    }
  }
}

// Compare the admitted neutral row to the captured client request and actual response.
// Call IDs are internal to DSH. Tool arguments on this wire are objects.
function sampleMessage(message) {
  const { role, content, tool_calls } = message
  if (!tool_calls) return { role, content }
  return {
    role,
    content: '',
    tool_calls: tool_calls.map(({ function: fn }) => ({
      function: { name: fn.name, arguments: JSON.parse(fn.arguments) },
    })),
  }
}

function verifySample(dir, seq, request, answer) {
  const args = ['-m', 'sievol.next_tool_call', join(dir, 'session.jsonl'), '--preview', String(seq)]
  for (const key of ['policy', 'scope', 'feedback', 'review', 'requests']) {
    args.push('--' + key, join(dir, key + '.json'))
  }
  const sample = JSON.parse(
    execFileSync('python3', args, {
      cwd: new URL('../../', import.meta.url),
      encoding: 'utf8',
    }),
  )
  check(isDeepStrictEqual(sample.prompt.map(sampleMessage), request.messages), 'sample prompt')
  check(isDeepStrictEqual(sample.tools, request.tools), 'sample tools')
  check(isDeepStrictEqual(sample.completion.map(sampleMessage), [answer.message]), 'sample target')
}

function audit(dir, write, seq) {
  const read = (name) =>
    readFileSync(join(dir, name + '.jsonl'), 'utf8')
      .trim()
      .split('\n')
      .map((line) => JSON.parse(line))
  const events = read('session')
  const adapters = read('adapter'),
    http = read('http'),
    answers = read('answer')
  const decisions = events.filter((e) => e.type === 'assistant/message')
  const trace = JSON.parse(
    execFileSync('python3', ['-m', 'sievol', join(dir, 'session.jsonl'), '--context'], {
      cwd: new URL('../../', import.meta.url),
      encoding: 'utf8',
    }),
  )
  const limits = new Set()
  if (events.some((e) => e.type === 'assistant/attempt')) limits.add('attempt')
  if (events.at(-1).type !== 'turn/end' || events.at(-1).data.reason.kind !== 'completed')
    limits.add('incomplete')
  check(
    decisions.length > 0 &&
      [trace.transitions, adapters, http, answers].every((rows) => rows.length === decisions.length),
    'request count',
  )
  const records = decisions.map(({ seq, data }, i) => {
    const adapter = adapters[i],
      req = http[i],
      answer = answers[i],
      { state } = trace.transitions[i]
    const at = ' at decision ' + seq
    check([adapter, req, answer].every((r) => r.n === i + 1) && state.before_seq === seq, 'order' + at)
    check(
      data.message.source.provider === 'ollama' && data.message.source.model === 'qwen3:latest',
      'model' + at,
    )
    if (state.tool_scope !== 'static') limits.add('nonstatic_tools')
    check(answer.done_reason === 'stop', 'stop reason' + at)
    verifyMessage(data.message, answer.message, 'response' + at, limits)
    const snapshot_ref = digest(adapter.messages),
      tools_ref = digest(adapter.tools)
    check(snapshot_ref === state.snapshot_ref && tools_ref === state.tools_ref, 'DSH replay' + at)
    check(
      isDeepStrictEqual(
        req.tools,
        adapter.tools.map((fn) => ({ type: 'function', function: fn })),
      ),
      'HTTP tools' + at,
    )
    check(req.messages.length === adapter.messages.length, 'HTTP history' + at)
    adapter.messages.forEach((msg, j) =>
      verifyMessage(msg, req.messages[j], 'HTTP message ' + j + at, limits),
    )
    return { decision_seq: seq, snapshot_ref, tools_ref }
  })
  const trace_id = trace.trace_id
  if (seq !== undefined) {
    const i = decisions.findIndex((d) => d.seq === seq)
    check(!limits.size && i >= 0, 'unsupported session or decision')
    verifySample(dir, seq, http[i], answers[i])
  }
  if (write) {
    check(!limits.size, 'unsupported projection or incomplete session')
    const proof = {
      schema: 'sievol.request-checks',
      trace_id,
      source: 'provider_capture',
      projection: 'dsh_ollama_local',
      records,
    }
    writeFileSync(join(dir, 'requests.json'), JSON.stringify(proof, null, 2) + '\n', {
      flag: 'wx',
      mode: 0o600,
    })
  }
  console.log(
    JSON.stringify({
      trace_id,
      matched: records.length,
      history_lengths: http.map((r) => r.messages.length),
      limits: [...limits],
      written: write,
      verified_sample: seq,
    }),
  )
}

const [dir, flag, rawSeq, ...extra] = process.argv.slice(2)
const valid =
  flag === '--verify-sample'
    ? /^\d+$/.test(rawSeq) && Number.isSafeInteger(Number(rawSeq))
    : (flag === undefined || flag === '--write') && rawSeq === undefined
if (!dir || !valid || extra.length)
  throw Error('Usage: node compare.mjs DIR [--write | --verify-sample SEQ]')
audit(resolve(dir), flag === '--write', rawSeq === undefined ? undefined : Number(rawSeq))
