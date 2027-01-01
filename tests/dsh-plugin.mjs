// Run against an installed package, outside the host's dependency tree.
// node tests/dsh-plugin.mjs local/plugin-dev "$DSH_HOME/profiles/web/node_modules/@simindlabs/sievol" --enhanced
import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { tmpdir } from 'node:os'
import { existsSync, mkdirSync, mkdtempSync, rmSync, readFileSync, statSync, writeFileSync } from 'node:fs'
import { createRequire } from 'node:module'
import { resolve } from 'node:path'
import { pathToFileURL } from 'node:url'

const host = createRequire(resolve(process.argv[2], 'package.json'))
const load = (name) => import(pathToFileURL(host.resolve('@deepseek-ai/' + name)))
const { Context } = await load('cordis')
const { default: Commands } = await load('dsh-commands')
const { SessionDataService, ArraySessionData } = await load('dsh-session-data')
const { checkSessionLog, buildSessionHeader } = await load('dsh-session')
const { Session } = await load('dsh-session-store')
const plugin = await import(pathToFileURL(resolve(process.argv[3], 'index.mjs')))
const fixture = readFileSync(new URL('../examples/recovery.jsonl', import.meta.url), 'utf8')
let changed = false
class Memory extends SessionDataService {
  async open(id) {
    const events = id === 'empty' ? [] : fixture.trim().split('\n').map(JSON.parse)
    if (changed) events[2].data.content[0].text = 'Changed task'
    return new ArraySessionData(checkSessionLog(id, buildSessionHeader(id, { cwd: id === "elsewhere" ? tmpdir() : home }), events, 0, 'restore'), this)
  }
}
const home = mkdtempSync(resolve(tmpdir(), 'sievol-review-'))
process.env.DSH_HOME = home
const ctx = new Context()
async function agentFor(id) {
  const session = Session.fromData(await ctx.sessionData.open(id), { mode: 'restore' })
  return { ctx, session }
}
async function execute(agent, input, kind = 'success') {
  const { result } = await ctx.commands.execute(agent, input, [], new AbortController().signal)
  assert.equal(result.kind, kind, result.text)
  assert.doesNotMatch(result.text, /private\.py|pytest|secret-argument/)
  return result.text
}
try {
  await ctx.plugin(Memory)
  await ctx.plugin(Commands)
  await ctx.plugin(plugin)
  const agent = await agentFor('recovery')
  const empty = await agentFor('empty')
  assert(ctx.commands.list(agent).some(({ name }) => name === 'sievol'))
  const [report, blank] = await Promise.all([execute(agent, '/sievol'), execute(empty, '/sievol')])
  assert.match(blank, /没有可复盘/)
  assert.match(await execute(empty, '/sievol export 4', 'error'), /没有可复核/)
  assert.match(await execute(empty, '/sievol review 4', 'error'), /没有可复核/)
  assert.match(report, /共 4 次决策/)
  assert.match(report, /(?:复测摘要显示通过|测试摘要由失败转为通过)，复查缺少退出码/)
  assert.equal(report.match(/复查缺少退出码/g)?.length, 1)
  assert.equal(report.includes('复查时的上下文包含原异常'), process.argv.includes('--enhanced'))
  assert.equal(await execute(agent, '/sievol report'), report)
  assert.match(report, /4 个工具请求，已匹配 4 条返回，0 个请求未见返回/)
  assert.match(report, /## 使用范围[\s\S]*复盘不会授权或导出样本/)
  assert.doesNotMatch(report, /python3 -m sievol/)
  assert.equal(report.includes('4 → 19 同参复查'), process.argv.includes('--enhanced'))
  if (process.argv.includes('--fallback')) assert.match(report, /增强扩展与当前 Python 不匹配/)
  assert.match(report, /sievol path/)
  const path = await execute(agent, '/sievol path')
  assert.match(path, /第 1\/1 页[\s\S]*4 · 验证[\s\S]*19 · 验证/)
  assert.equal(await execute(agent, '/sievol path 1'), path)
  const detail = await execute(agent, '/sievol decision 14')
  assert.match(detail, /决策 14 · 修改[\s\S]*返回 16[\s\S]*4 → 19 同参复查/)
  assert.doesNotMatch(detail, /approve|export|授权码/)
  assert.match(await execute(agent, '/sievol decision 15', 'error'), /未找到决策 15/)
  assert.match(await execute(agent, '/sievol path 2', 'error'), /页码超出范围/)
  assert.equal(existsSync(resolve(home, '.sievol')), false)
  const samples = await execute(agent, '/sievol check')
  assert.match(samples, /可构造 0 项，暂缓 4 项/)
  assert.match(samples, /候选预览（4 \/ 4）\r?\n- 决策 19 · 暂缓/)
  assert.match(samples, /决策前 7 条消息。目标：1 次工具调用（验证）。执行：测试摘要显示通过/)
  assert.match(samples, /决策 4 · 暂缓 · 复核异常原因/)
  assert.match(samples, /未导出样本或授权训练/)
  assert.match(samples, /缺少使用许可 · 4 项/)
  assert.doesNotMatch(samples, /无法完整回放/)
  assert.match(samples, /可逐条复核的暂缓决策 4 项，其中已核对独立请求 0 项/)
  assert.match(samples, /即使获批也无法导出/)
  const open = async () => {
    const card = await execute(agent, '/sievol review 19')
    assert.match(card, /决策 19、执行 20 和结果 21/)
    return card.match(/approve ([0-9a-f]{12})/)[1]
  }
  const other = await agentFor('other')
  await execute(empty, '/sievol policy allow read')
  assert.match(await execute(empty, '/sievol policy'), /read/)
  assert.match(await execute(agent, '/sievol policy'), /未设置会话策略/)
  await execute(agent, '/sievol policy allow *', 'error')
  const replaced = await open()
  const code = await open()
  assert.match(await execute(agent, '/sievol review 19 approve ' + replaced, 'error'), /确认码无效/)
  const approve = '/sievol review 19 approve ' + code
  assert.match(await execute(other, approve, 'error'), /确认码无效/)
  assert.match(await execute(agent, '/sievol review 9 approve ' + code, 'error'), /确认码无效/)
  assert.match(await execute(agent, approve), /人工复核已通过/)
  assert.match(await execute(agent, approve, 'error'), /确认码无效/)
  const reviewed = await execute(agent, '/sievol check')
  assert.match(reviewed, /决策 19 · 暂缓 · 人工复核已通过/)
  assert.match(reviewed, /缺少使用许可 · 3 项/)
  assert.match(reviewed, /缺少独立请求核对 · 4 项/)
  assert.match(reviewed, /工具选择待复核 · 3 项/)
  assert.match(reviewed, /可构造 0 项/)
  assert.equal(await execute(other, '/sievol check'), samples)
  assert.equal(await execute(await agentFor('recovery'), '/sievol check'), reviewed)
  changed = true
  const rewritten = await agentFor('recovery')
  changed = false
  assert.equal(await execute(rewritten, '/sievol check'), samples)
  const stale = await open()
  assert.match(await execute(rewritten, '/sievol review 19 approve ' + stale, 'error'), /确认码无效/)
  assert.match(await execute(agent, '/sievol review 19 deny ' + await open()), /已拒绝使用/)
  assert.match(await execute(agent, '/sievol check'), /暂缓 3 项，排除 1 项/)
  assert.match(await execute(agent, '/sievol review 19 revoke ' + await open()), /未授权状态/)
  assert.equal(await execute(agent, '/sievol check'), samples)
  assert.match(await execute(agent, '/sievol review 999', 'error'), /没有可复核/)
  assert.match(await execute(agent, '/sievol export 19', 'error'), /请先用/)
  const drafts = JSON.parse(readFileSync(resolve(process.argv[3], 'package.json'))).sievolDrafts
  const learning = drafts && !process.argv.includes('--fallback') && (await execute(agent, '/sievol memory')).includes('memory export')
  const accept = async (who, action) => {
    const preview = await execute(who, '/sievol memory ' + action)
    return execute(who, preview.match(/\/sievol memory confirm [a-f0-9]{12}/)[0])
  }
  let origin
  if (learning) {
    origin = (await accept(agent, 'save 4 PRIVATE_DRAFT')).match(/[a-f0-9]{12}/)[0]
    assert.match(await execute(agent, '/sievol memory export ' + origin, 'error'), /请先用/)
  }
  const card = await execute(agent, '/sievol review 4')
  await execute(agent, card.match(/\/sievol review 4 approve [0-9a-f]{12}/)[0])
  const missing = await execute(agent, '/sievol export 4', 'error')
  assert.match(missing, /requests.json.*policy.json/)
  const digest = missing.match(/evidence\/([0-9a-f]{64})/)[1]
  const dir = resolve(home, '.sievol/evidence', digest)
  const target = resolve(home, '.sievol/exports', digest + '-4.jsonl')
  mkdirSync(dir, { recursive: true })
  const save = (name, value) => writeFileSync(resolve(dir, name + '.json'), JSON.stringify(value))
  const loadFixture = name => JSON.parse(readFileSync(new URL('../examples/sft/' + name + '.json', import.meta.url)))
  const policy = loadFixture('alignment-policy')
  const scope = loadFixture('repair-scope')
  scope.trace_id = 'sha256:' + digest
  // Simulated provider input at the first call. Do not derive digests from replay.
  const ref = value => 'sha256:' + createHash('sha256').update(JSON.stringify(value)).digest('hex')
  const prompt = [{ id: 'q', role: 'user', source: { kind: 'user' }, content: [
    { type: 'text', text: 'Inspect the failure, change the file and rerun the same tests.' },
  ] }]
  const tools = [{ name: 'bash', description: 'Run commands', parameters: { type: 'object' } }]
  const record = { decision_seq: 4, snapshot_ref: ref(prompt), tools_ref: ref(tools) }
  const requests = { schema: 'sievol.request-checks', trace_id: scope.trace_id,
    source: 'provider_capture', records: [record] }
  save('requests', { ...requests, source: 'synthetic_fixture' })
  assert.match(await execute(agent, '/sievol check', 'error'), /检查失败/)
  assert.match(await execute(agent, '/sievol export 4', 'error'), /未导出/)
  save('requests', { ...requests, records: [{ ...record, tools_ref: ref([]) }] })
  assert.match(await execute(agent, '/sievol export 4', 'error'), /未导出/)
  save('requests', requests)
  const partial = await execute(agent, '/sievol check')
  assert.match(partial, /已核对独立请求 1 项/)
  assert.match(partial, /候选预览.*\r?\n- 决策 4 · 暂缓/)
  save('scope', scope)
  save('policy', policy)
  await execute(agent, '/sievol policy allow bash')
  policy.rules[0].params.names = ['read']
  save('policy', policy)
  assert.match(await execute(agent, '/sievol export 4', 'error'), /policy_veto/)
  assert(!existsSync(target))
  policy.rules[0].params.names = ['bash']
  save('policy', policy)
  assert.match(await execute(agent, '/sievol check'), /决策 4 已准入/)
  if (learning) {
    assert.match(await execute(agent, '/sievol memory export ' + origin), /已导出决策 4/)
    assert(!readFileSync(target, 'utf8').includes('PRIVATE_DRAFT'))
    assert.match(await execute(agent, '/sievol memory progress ' + origin), /关联导出记录 1 条（原始经历 1 条，后续采用 0 条）.*训练情况未知/)
    await accept(agent, 'delete ' + origin)
    if ((await execute(agent, '/sievol memory')).includes('memory export-used')) {
      const prior = await agentFor('prior')
      const ref = (await accept(prior, 'save 14 PRIVATE_PRIOR')).match(/[a-f0-9]{12}/)[0]
      await accept(agent, 'feedback ' + ref + ' 4 support used')
      assert.match(await execute(agent, '/sievol memory candidates'), /决策 4 .*返回有异常.*sievol review 4/)
      assert.match(await execute(prior, '/sievol memory export-used ' + ref, 'error'), /缺少/)
      assert.match(await execute(agent, '/sievol memory export-used ' + ref, 'error'), /未覆盖/)
      const original = readFileSync(target, 'utf8')
      rmSync(target)
      assert.match(await execute(agent, '/sievol memory export-used ' + ref), /已导出决策 4/)
      assert.match(await execute(agent, '/sievol memory progress ' + ref), /原始经历 0 条，后续采用 1 条/)
      assert.equal(readFileSync(target, 'utf8'), original)
      await accept(agent, 'undo ' + ref)
      assert.match(await execute(agent, '/sievol memory candidates'), /暂无/)
      assert.match(await execute(agent, '/sievol memory export-used ' + ref, 'error'), /缺少/)
      await accept(prior, 'delete ' + ref)
    }
  } else {
    assert.match(await execute(agent, '/sievol export 4'), /已导出决策 4/)
  }
  const row = JSON.parse(readFileSync(target, 'utf8'))
  assert.deepEqual(Object.keys(row).sort(), ['completion', 'prompt', 'tools'])
  assert.deepEqual(row.prompt, [{ role: 'user', content: prompt[0].content[0].text }])
  assert.equal(row.completion[0].tool_calls[0].function.name, 'bash')
  if (process.platform !== 'win32') assert.equal(statSync(target).mode & 0o077, 0)
  assert.match(await execute(agent, '/sievol export 4', 'error'), /未覆盖/)
  assert.match(await execute(other, '/sievol export 4', 'error'), /请先用/)
  const again = await execute(agent, '/sievol review 4')
  await execute(agent, again.match(/\/sievol review 4 revoke [0-9a-f]{12}/)[0])
  assert.match(await execute(agent, '/sievol export 4', 'error'), /请先用/)
  assert.deepEqual(JSON.parse(readFileSync(target, 'utf8')), row)
  const help = await execute(agent, '/sievol help')
  assert.match(help, /sievol check/)
  assert.equal(await execute(agent, '/sievol secret-argument', 'error'), help)
  assert.equal(await execute(agent, '/sievol'), report)
  assert.doesNotMatch(JSON.stringify(await agent.session.readonlyView().readEvents()), /secret-argument/)

  assert.equal(help.includes('/sievol memory'), Boolean(drafts))
  if (drafts && process.argv.includes('--fallback')) {
    assert.match(await execute(agent, '/sievol memory', 'error'), /不支持经验草稿/)
  } else if (drafts) {
    const cmd = (who, action = '', kind) => execute(who, '/sievol memory' + action, kind)
    const confirm = result => result.match(/ confirm [a-f0-9]{12}/)[0]
    const idea = '改动后核对测试范围'
    const save = ' save 14 ' + idea
    const source = await agentFor('notes')
    assert.match(await cmd(source), /草稿 0 条/)
    assert.match(await cmd(source, ' save 15 无效', 'error'), /未找到/)
    const preview = await cmd(source, save)
    assert(!preview.includes(idea))
    assert.match(await cmd(empty, confirm(preview), 'error'), /确认码无效/)
    const saved = await cmd(source, confirm(preview))
    const key = saved.match(/[a-f0-9]{12}/)[0]
    assert.match(await cmd(source, confirm(preview), 'error'), /确认码无效/)
    assert.match(await cmd(source, confirm(await cmd(source, save))), new RegExp(key))
    const reopened = await agentFor('notes')
    assert.match(await cmd(reopened), /草稿 1 条/)
    assert(!JSON.stringify(await source.session.readonlyView().readEvents()).includes(idea))
    assert.match(await cmd(reopened, ' source ' + key), /决策 14 · 修改/)
    changed = true
    assert.match(await cmd(await agentFor('notes'), ' source ' + key, 'error'), /无法核对来源/)
    changed = false
    assert.match(await cmd(empty, ' source ' + key, 'error'), /原会话/)
    assert.match(await cmd(await agentFor('elsewhere')), /草稿 0 条/)
    assert.equal((await cmd(empty, ' show ' + key)).includes(idea), true)
    if (learning) {
      const examiner = await agentFor('exam')
      assert.match(await cmd(examiner, ' recall 测试'), new RegExp(key))
      assert.match(await cmd(examiner, ' recall unrelated'), /未找到/)
      await accept(examiner, 'test ' + key + ' model-v1 19 blind pass')
      assert.match(await cmd(source, ' progress ' + key), /无提示通过 1\/1/)
      await accept(examiner, 'untest ' + key)
      assert.match(await cmd(source, ' progress ' + key), /暂无评测/)
    }
    if ((await cmd(source)).includes('memory feedback')) {
      const voter = await agentFor('feedback')
      assert.match(await cmd(source, ' status ' + key), /未评分/)
      assert.match(await cmd(source, ' feedback ' + key + ' 19 support', 'error'), /来源会话/)
      const vote = ' feedback ' + key + ' 19 support used'
      const first = await cmd(voter, vote)
      assert.match(first, /明确采用/)
      assert.match(await cmd(source, ' status ' + key), /未评分/)
      assert.match(await cmd(voter, confirm(first)), /可信度 0.67[\s\S]*明确采用 1/)
      assert.match(await cmd(await agentFor('feedback'), ' status ' + key), /本会话决策 19/)
      assert.match(await cmd(voter, vote, 'error'), /已反馈/)
      assert.match(await cmd(voter, confirm(await cmd(voter, ' undo ' + key))), /未评分/)
      assert.match(await cmd(voter, confirm(await cmd(voter, ' feedback ' + key + ' 19 challenge'))), /可信度 0.33/)
      assert.match(await cmd(source, ' status ' + key), /反例 1/)
      assert.match(await cmd(source, ' sleeping'), /休眠工作区经验草稿 0 条/)
    }
    assert.match(await cmd(empty, confirm(await cmd(empty, ' delete ' + key))), /已删除/)
    assert.match(await cmd(source), /草稿 0 条/)
  }
  console.log('DSH plugin checks passed', process.argv[3])
} finally {
  await ctx.fiber.dispose()
  rmSync(home, { recursive: true, force: true })
}
