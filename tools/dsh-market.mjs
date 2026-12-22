// Build the listing from the installed candidate. A real index requires the
// registry's matching tarball integrity and publication time.
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { createRequire } from 'node:module'
import { resolve } from 'node:path'
import { pathToFileURL } from 'node:url'

const [host, installed, integrity, registryFile] = process.argv.slice(2)
const load = createRequire(resolve(host, 'package.json'))
const { parseMarketIndex, marketInstallTarget } = await import(
  pathToFileURL(load.resolve('@deepseek-ai/dsh-plugin-market-index'))
)
const read = name => readFileSync(resolve(installed, name))
const manifest = JSON.parse(read('package.json'))
const { name, version, author, keywords, engines, publishConfig } = manifest
assert.equal(name, '@simindlabs/sievol')
assert.equal(manifest.private, undefined)
assert.equal(manifest.sievolEngine, undefined)
assert.equal(manifest.dsh.bundle.patch, './cordis.patch.yml')
assert.equal(publishConfig.registry, 'https://registry.npmjs.org/')
const en = JSON.parse(read('locale/en.json')).meta
const zh = JSON.parse(read('locale/zh.json')).meta
assert.equal(en.description, manifest.description)
for (const locale of [en, zh]) {
  assert.equal(locale.title, 'SiEvol')
  assert(locale.description && read(locale.detail).length)
}
const release = {
  version,
  publishTimestamp: 0,
  engines: { dsh: engines.dsh },
  source: { type: 'npm', registry: publishConfig.registry },
}
if (registryFile) {
  const published = JSON.parse(readFileSync(registryFile))
  assert.equal(published.name, name)
  assert.equal(published.versions[version].dist.integrity, integrity)
  release.publishTimestamp = Math.floor(Date.parse(published.time[version]) / 1000)
  assert(release.publishTimestamp > 0)
}
const index = {
  format: 1,
  title: author,
  plugins: [{
    name, author,
    title: { en: en.title, zh: zh.title },
    description: { en: en.description, zh: zh.description },
    metadata: { keywords },
    icon: 'data:image/svg+xml;base64,' + read(manifest.icon).toString('base64'),
    versions: [release],
  }],
}
const [plugin] = parseMarketIndex(index, 'https://example.invalid/index.json').plugins
const target = marketInstallTarget(plugin.name, plugin.versions[0])
assert.equal(target.spec, name + '@' + version)
assert.equal(target.registry.replace(/\/$/, ''), 'https://registry.npmjs.org')
// A template should fail validation if accidentally used as a live index.
if (!registryFile) release.publishTimestamp = null
console.log(JSON.stringify(index, null, 2))
