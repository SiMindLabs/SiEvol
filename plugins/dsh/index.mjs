import { randomBytes, createHash } from 'node:crypto'
import { readFileSync } from 'node:fs'
import { execFile } from 'node:child_process'
import { resolve as absolutePath } from 'node:path'
import { fileURLToPath } from 'node:url'

import { observeRequests } from './capture.mjs'

export const name = 'sievol'
export const inject = ['commands']

const root = fileURLToPath(new URL('.', import.meta.url))
const limit = 64 * 1024 * 1024
const drafts = JSON.parse(readFileSync(new URL('./package.json', import.meta.url), 'utf8')).sievolDrafts === true
const pending = new WeakMap()
const usage = '/sievol 或 /sievol report  只读复盘当前会话\n/sievol path [页码]  查看完整决策路径\n/sievol decision <决策序号> [页码]  只读查看请求、返回和复查证据\n/sievol check  预览工具调用候选并检查准入条件\n/sievol review <决策序号>  查看并复核单条候选\n/sievol policy allow <工具名...>  设置本会话的训练工具范围\n/sievol policy  查看范围，policy clear 清除\n/sievol export <决策序号>  导出一条已授权的本地 SFT 样本' +
  (drafts ? '\n/sievol memory  查看工作区经验和操作帮助' : '')
const failure = (text) => ({ kind: 'error', text })

function analyze(mode, lines, signal, sessionId) {
  const python = process.env.SIEVOL_PYTHON || (process.platform === 'win32' ? 'python' : 'python3')
  const env = { ...process.env, SIEVOL_SESSION_ID: sessionId, SIEVOL_NODE: process.execPath }
  if (env.DSH_HOME) env.DSH_HOME = absolutePath(env.DSH_HOME)
  return new Promise((resolve) => {
    const child = execFile(
      python, ['-I', '-S', '-B', '-X', 'utf8', 'runner.py', ...mode.split(/\s+/)],
      { cwd: root, env, signal, timeout: 60000, maxBuffer: 256 * 1024, windowsHide: true },
      (err, stdout) => {
        // DSH persists command results. Never forward raw exceptions or stderr.
        if (signal.aborted) return resolve(failure('SiEvol 已取消。'))
        if (err?.code === 'ENOENT' || err?.code === 78) return resolve(failure('请安装含 SQLite 的 Python 3.10+，或用 SIEVOL_PYTHON 指定解释器路径。'))
        if (err?.code === 65 && stdout.trim()) return resolve(failure(stdout.trim()))
        if (err?.killed) return resolve(failure('分析超时，请稍后重试。'))
        if (err || !stdout.trim()) return resolve(failure('无法分析会话，请检查 Python 版本和会话完整性。'))
        resolve({ kind: 'success', text: stdout.trim() })
      },
    )
    child.stdin?.on('error', () => child.kill())
    child.stdin?.end(lines)
  })
}

async function memory(session, input, lines, signal, captures = []) {
  const cwd = session.header?.cwd
  if (!cwd) return failure('缺少会话工作目录，无法访问经验库。')
  const send = (action, data, source = []) => analyze('memory',
    JSON.stringify({ cwd, action, ...data }) + '\n' + source.join(''), signal, session.id)
  const save = /^memory save (0|[1-9]\d{0,9}) (.{1,1000})$/u.exec(input)
  const confirm = /^memory confirm ([a-f0-9]{12})$/.exec(input)
  const feedback = /^memory feedback ([a-f0-9]{12}) (0|[1-9]\d{0,9}) (support|challenge|unknown)( used)?$/.exec(input)
  const recall = /^memory recall (.{1,200})$/u.exec(input)
  if (recall) return send('recall', { query: recall[1] })
  const probe = /^memory test ([a-f0-9]{12}) ([A-Za-z0-9][A-Za-z0-9._:/-]{0,79}) (0|[1-9]\d{0,9}) (blind|aided) (pass|fail|unknown)$/.exec(input)
  const item = /^memory (show|status|source|delete|undo|export|export-used|progress|untest) ([a-f0-9]{12})$/.exec(input)
  const list = /^memory(?: (list|sleeping)(?: ([1-9]\d{0,5}))?)?$/.exec(input)
  if (list) return send('list', { page: Number(list[2] || 1), sleeping: list[1] === 'sleeping' })
  if (input === 'memory candidates') return send('candidates', {}, lines)
  if (item && ['export', 'export-used'].includes(item[1])) return send(item[1], { id: item[2], captures }, lines)
  if (item && !['undo', 'untest', 'delete'].includes(item[1])) return send(item[1], { id: item[2] }, item[1] === 'source' ? lines : [])
  if (!save && !confirm && !item && !feedback && !probe) return failure('用 /sievol memory 查看操作说明。经验限单行 1000 字。')
  const previous = pending.get(session)
  pending.delete(session)
  if (previous) clearTimeout(previous.timer)
  if (confirm && (!previous || previous.token !== confirm[1] || previous.cwd !== cwd || previous.until < Date.now())) {
    return failure('确认码无效或已过期，请重新预览。')
  }
  const data = confirm ? previous.data
    : probe ? { id: probe[1], model: probe[2], seq: Number(probe[3]), mode: probe[4], outcome: probe[5] }
    : item?.[1] === 'untest' ? { id: item[2], outcome: 'undo' }
    : feedback ? { id: feedback[1], seq: Number(feedback[2]), verdict: feedback[3], used: Boolean(feedback[4]) }
    : save ? { seq: Number(save[1]), idea: save[2] }
    : { id: item[2], verdict: item[1] === 'undo' ? 'undo' : undefined }
  const source = data.seq === undefined ? [] : lines.slice(0, data.seq + 1)
  const hash = createHash('sha256').update(source.join('')).digest('hex')
  const action = data.outcome ? 'test' : data.verdict ? 'feedback' : data.id ? 'delete' : 'save'
  if (confirm) {
    if (previous.hash !== hash) return failure('来源已变更，请重新预览。')
    return send(action, data, source)
  }
  const result = await send(action === 'save' ? 'preview' : 'preview-' + action, data, source)
  if (result.kind !== 'success') return result
  const token = randomBytes(6).toString('hex')
  const timer = setTimeout(() => {
    if (pending.get(session)?.token === token) pending.delete(session)
  }, 300000)
  timer.unref()
  pending.set(session, { data, token, hash, cwd, timer, until: Date.now() + 300000 })
  result.text += '\n5 分钟内确认请执行 /sievol memory confirm ' + token
  return result
}

async function run({ agent, rawInput, commandId, signal }, lookup) {
  const command = rawInput.trim()
  const input = command === 'report' ? '' : command
  if (input === 'help') return { kind: 'success', text: usage }
  const inspect = /^(?:path|decision (?:0|[1-9]\d{0,9}))(?: [1-9]\d{0,9})?$/.test(input)
  const review = /^review\s+(?:0|[1-9]\d{0,9})(?:\s+(?:approve|deny|revoke)\s+[0-9a-f]{12})?$/.test(input)
  const exporting = /^export (?:0|[1-9]\d{0,9})$/.test(input)
  const policy = /^policy(?: clear| allow(?: [a-zA-Z0-9_.:-]{1,100}){1,32})?$/.test(input)
  const isMemory = drafts && /^memory(?: |$)/.test(input)
  if (input && !isMemory && !inspect && input !== 'check' && !review && !exporting && !policy) return failure(usage)
  const memoryExport = isMemory && /^memory export(?:-used)? /.test(input)
  const needsCapture = input && !inspect && (!isMemory || memoryExport)
  const id = agent.session.id
  if ((needsCapture || isMemory) && (typeof id !== 'string' || !id)) return failure('无法确认会话身份。')
  try {
    signal.throwIfAborted()
    if (policy) return await analyze(input, '', signal, id)
    // Listing, showing and deleting drafts never require the session log.
    if (isMemory && !memoryExport && input !== 'memory candidates' && !/^memory (?:source|save|feedback|test) /.test(input) &&
        !(input.startsWith('memory confirm ') && pending.get(agent.session)?.data.seq !== undefined)) {
      return await memory(agent.session, input, [], signal)
    }
    const captures = []
    const events = await agent.session.readonlyView().readEvents()
    signal.throwIfAborted()
    const lines = []
    let bytes = 0
    let decisions = 0
    let found = false
    let snapshotEnd = 0
    for (const event of events) {
      // Exclude this command and anything appended while reading the snapshot.
      if (event.type === 'command/run' && event.data.commandId === commandId) {
        found = true
        break
      }
      if (event.type === 'assistant/message') {
        decisions++
        if (needsCapture) {
          const request = lookup(id, event)
          if (request) captures.push(request)
        }
      }
      const line = JSON.stringify(event) + '\n'
      bytes += Buffer.byteLength(line)
      if (bytes > limit) return failure('会话超过 64 MiB，请使用离线复盘。')
      lines.push(line)
      // Trailing command receipts must not change the evidence snapshot.
      if (event.type !== 'command/run' && event.type !== 'command/done') snapshotEnd = lines.length
    }
    if (!found) return failure('当前会话快照不完整，请重试。')
    if (memoryExport || input === 'memory candidates') lines.length = snapshotEnd
    if (isMemory) return await memory(agent.session, input, lines, signal, captures)
    if (!decisions && (review || exporting)) return failure('当前会话还没有可复核或导出的模型决策。')
    if (!decisions) return { kind: 'success', text: '当前会话还没有可复盘的模型决策。' }
    if (needsCapture) {
      lines.length = snapshotEnd
      lines.unshift(JSON.stringify(captures) + '\n')
    }
    return await analyze(input || 'report', lines.join(''), signal, id)
  } catch {
    return failure(signal.aborted ? 'SiEvol 已取消。' : '无法读取或分析当前会话。')
  }
}

export function apply(ctx) {
  const lookup = observeRequests(ctx)
  const active = new Set()
  ctx.effect(function* () {
    yield async () => { await Promise.allSettled(active) }
    yield ctx.commands.register({
      name, description: 'SiEvol · 复盘当前会话，检查工具调用样本',
      input: { hint: '留空复盘，path 查看路径，decision 查看决策，check 检查样本，review 单条复核，policy 设置范围，export 导出，help 查看帮助' },
      recordInput: false,
      handler(invocation) {
        const operation = run(invocation, lookup)
        active.add(operation)
        operation.finally(() => active.delete(operation))
        return operation
      },
    })
  }, 'SiEvol command')
}
