import { expect, test, type Page } from '@playwright/test'
import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'
import { pathToFileURL } from 'node:url'
import type { Book, Event } from '../src/reader/bridge'

const bytes = (path: string) => readFileSync(resolve('..', path)).toString('base64')
const sample = (id: string, ext: string, title: string): Book => ({
  id,
  file: `${title}.${ext}`,
  ext,
  title,
  favorite: false,
  last: 0,
  position: 0,
  track: 0,
  page: 1,
  count: 12,
  bpm: 84,
  preview: [],
  thumbnail: '',
})
const demo = { ...sample('demo', 'gp5', '初晴 · 分解和弦练习'), sample: true }
async function deliver(page: Page, event: Event) {
  await page.evaluate((event) => window.receive(event), event)
}

// Drive the shipped offline JS against a tiny native-message spy. Native file and audio I/O
// are covered by the Mac tests; no studio backend or local web server is needed here.
test.beforeEach(async ({ page }) => {
  await page.addInitScript(() => {
    const messages: unknown[] = []
    Object.assign(window, {
      messages,
      webkit: {
        messageHandlers: { reader: { postMessage: (value: unknown) => messages.push(value) } },
      },
    })
  })
  await page.goto(pathToFileURL(resolve('../macos/dist/Resources/Web/index.html')).href)
  await page.waitForFunction(() => typeof window.receive === 'function')
  await deliver(page, { kind: 'library', items: [demo, sample('mid', 'mid', '练习 01')] })
})

for (const size of [
  { width: 1250, height: 850 },
  { width: 850, height: 615 },
])
  test('首页、跟弹与循环布局 ' + size.width, async ({ page }, info) => {
    await page.setViewportSize(size)
    const input = page.getByRole('textbox', { name: '搜索曲谱' })
    await input.fill('初晴')
    await expect(page.locator('.card')).toHaveCount(1)
    await input.clear()
    await page.getByText('MIDI', { exact: true }).first().click()
    await expect(page.locator('.card')).toHaveCount(1)
    await page.getByRole('button', { name: '全部', exact: true }).click()
    await page.getByRole('button', { name: '收藏曲谱' }).first().click()
    await deliver(page, {
      kind: 'library',
      items: [{ ...demo, favorite: true }, sample('mid', 'mid', '练习 01')],
    })
    await page.getByText('我的收藏').click()
    await expect(page.locator('.card')).toHaveCount(1)
    await page.getByText('曲谱库', { exact: true }).click()
    await page.screenshot({ path: info.outputPath('home.png') })
    await page.getByText('试弹这首曲子').click()
    await deliver(page, {
      kind: 'load',
      item: demo,
      source: bytes('macos/examples/demo.gp5'),
      batch: false,
      ticket: 'demo',
    })
    await expect(page.locator('.reader-current')).toBeVisible()
    await expect(page.locator('.reader-chord-list')).toContainText('Am')
    await page.getByRole('button', { name: '循环', exact: true }).click()
    await page.getByLabel('起始小节').fill('2')
    await page.getByLabel('结束小节').fill('4')
    await page.getByText('设置循环').click()
    await expect(page.locator('.reader-loop')).toHaveCount(3)
    await page.getByLabel('播放速度').selectOption('0.75')
    await page.keyboard.press('m')
    await deliver(page, { kind: 'time', id: 'demo', beat: 4.25, playing: true })
    await expect(page.locator('.counter')).toContainText('63 BPM')
    await expect(page.locator('.reader-chord-card.is-active')).toContainText('Am')
    await page.screenshot({ path: info.outputPath('player.png') })
    const positions = await page
      .locator('.score-area,.reader-chords,.reader-fingerboard,.transport')
      .evaluateAll((els) => els.map((e) => e.getBoundingClientRect().toJSON()))
    expect(positions).toHaveLength(4)
    for (let i = 1; i < positions.length; i++)
      expect(positions[i].top).toBeGreaterThanOrEqual(positions[i - 1].bottom - 1)
    expect(positions.at(-1).bottom).toBeLessThanOrEqual(size.height)
    expect(
      await page.locator('.controls').evaluate((e) => e.scrollWidth <= e.clientWidth),
    ).toBeTruthy()
    await page.getByText('曲谱库', { exact: true }).last().click()
    const messages = await page.evaluate(() => Reflect.get(window, 'messages'))
    for (const cmd of ['favorite', 'open', 'accepted', 'loop', 'rate', 'click', 'home'])
      expect(messages.some((m: { cmd: string }) => m.cmd === cmd)).toBeTruthy()
    await deliver(page, { kind: 'home', search: false })
    await expect(input).toBeVisible()
  })

test('三路混音、首拍校准和失效分轨', async ({ page }, info) => {
  await page.setViewportSize({ width: 850, height: 615 })
  await deliver(page, {
    kind: 'load',
    item: sample('lead', 'json', '主奏'),
    source: bytes('output/guitar/stems/Style-Lead.json'),
    batch: false,
    ticket: 'lead',
  })
  await expect(page.locator('.reader-note').first()).toBeVisible()
  const channels = {
    backing: { enabled: true, volume: 0.7, available: true, file: 'Style-backing.flac' },
    original: { enabled: true, volume: 0.8, available: false, file: 'Style-lead.flac' },
    synth: { enabled: true, volume: 1, available: true, file: '' },
  }
  const tone = { program: 24, brightness: 0, reverb: 0 }
  const mix = {
    kind: 'mix',
    id: 'lead',
    firstBeat: 0.188291,
    automatic: true,
    channels,
    tone,
    followsDefault: true,
  } as const
  await deliver(page, mix)
  await deliver(page, { ...mix, id: 'other', firstBeat: 9 })
  await page.getByRole('button', { name: '混音', exact: true }).click()
  await expect(page.getByRole('switch', { name: '吉他原声' })).toBeDisabled()
  await expect(page.getByRole('switch', { name: '原曲伴奏' })).toBeChecked()
  await expect(page.getByLabel('录音首拍毫秒')).toHaveValue('188')
  await expect(page.locator('.mixer')).toBeInViewport({ ratio: 1 })
  await page.screenshot({ path: info.outputPath('mixer.png') })
  const preset = page.getByLabel('合成吉他音色')
  await expect(preset.locator('option')).toHaveCount(8)
  await expect(preset).toHaveValue('24')
  await preset.selectOption('27')
  await deliver(page, { ...mix, tone: { ...tone, program: 27 }, followsDefault: false })
  await page.getByRole('button', { name: '音色设置' }).click()
  await page.getByLabel('吉他亮度').press('ArrowLeft')
  await page.getByLabel('吉他混响').press('ArrowRight')
  await deliver(page, {
    ...mix,
    tone: { program: 27, brightness: -1, reverb: 1 },
    followsDefault: false,
  })
  await expect(page.locator('.tone-detail')).toContainText('-1 dB')
  await expect(page.locator('.tone-detail')).toContainText('1%')
  await expect(page.locator('.mixer')).toBeInViewport({ ratio: 1 })
  await page.screenshot({ path: info.outputPath('tone.png') })
  for (const name of ['设为默认', '跟随默认', '恢复初始'])
    await page.getByRole('button', { name }).click()
  await page.getByRole('switch', { name: '合成吉他' }).click()
  await page.getByLabel('选择吉他原声').click()
  await page.getByLabel('原曲伴奏音量').press('ArrowRight')
  await page.getByLabel('录音首拍毫秒').fill('-120')
  await page.getByLabel('录音首拍毫秒').press('Enter')
  await page.getByLabel('解除原曲伴奏关联').click()
  const messages = await page.evaluate(() => Reflect.get(window, 'messages'))
  expect(messages).toContainEqual(
    expect.objectContaining({ cmd: 'accepted', mediaStart: expect.closeTo(0.188291, 5) }),
  )
  expect(messages).toContainEqual({
    cmd: 'mix',
    id: 'lead',
    action: 'level',
    voice: 'synth',
    enabled: false,
  })
  for (const [key, value] of Object.entries({ program: 27, brightness: -1, reverb: 1 }))
    expect(messages).toContainEqual({ cmd: 'mix', id: 'lead', action: 'tone', key, value })
  for (const action of ['saveDefault', 'useDefault', 'factoryTone'])
    expect(messages).toContainEqual({ cmd: 'mix', id: 'lead', action })
  expect(messages).toContainEqual({ cmd: 'mix', id: 'lead', action: 'choose', voice: 'original' })
  expect(messages).toContainEqual({
    cmd: 'mix',
    id: 'lead',
    action: 'level',
    voice: 'backing',
    volume: 0.71,
  })
  expect(messages).toContainEqual({ cmd: 'mix', id: 'lead', action: 'align', value: -0.12 })
  expect(messages).toContainEqual({ cmd: 'mix', id: 'lead', action: 'unlink', voice: 'backing' })
  expect(messages.some((m: { cmd: string }) => m.cmd === 'seek')).toBeFalsy()
})

for (const ext of ['json', 'gp5'])
  test(`${ext} 区分刮弦、掌根制音和空弦`, async ({ page }, info) => {
    await page.setViewportSize({ width: 850, height: 615 })
    const item = sample('mutes', ext, '闷音对照')
    await deliver(page, {
      kind: 'load',
      item,
      ticket: item.id,
      batch: false,
      source: bytes(`frontend/reader-e2e/fixtures/Mutes.${ext}`),
    })
    if (ext === 'json') {
      await expect(page.locator('.reader-tone[data-technique=dead] .reader-note')).toHaveText(
        Array(5).fill('X'),
      )
      await expect(page.locator('.reader-tone[data-technique=palm_mute] .reader-note')).toHaveText([
        '2',
        '3',
        '0',
        '0',
      ])
      await expect(page.locator('.reader-palm-label')).toHaveCount(2)
      await expect(page.locator('.reader-note').first()).toHaveText('0')
    } else await expect(page.locator('.reader-current')).toBeVisible()
    const { muted, preview } = await page.evaluate(() =>
      Reflect.get(window, 'messages').find((m: { cmd: string }) => m.cmd === 'accepted'),
    )
    expect(muted).toHaveLength(9)
    expect(muted[0]).toEqual([1, 0.25, 3, expect.any(Number), 1])
    expect(muted[1]).toEqual([2, 1, 47, expect.any(Number), 2])
    await deliver(page, { kind: 'time', id: item.id, beat: 3, playing: true })
    const board = page.locator('.reader-fingerboard')
    await expect(board.locator('[data-technique=dead] text')).toHaveText('X')
    await expect(board.locator('[data-technique=dead] circle')).toHaveCount(0)
    await expect(board.locator('[data-technique=palm_mute] title')).toHaveText(
      '6弦 3品 G2 P.M. 掌根制音',
    )
    await expect(board.locator('[data-technique=palm_mute] circle')).toHaveCount(1)
    const legend = await board.locator('.reader-articulations').boundingBox()
    const neck = await board.locator('svg').boundingBox()
    expect(legend!.x + legend!.width).toBeLessThanOrEqual(neck!.x)
    await page.screenshot({ path: info.outputPath(`mutes-${ext}.png`) })
    await deliver(page, { kind: 'time', id: item.id, beat: 4, playing: false })
    await expect(board.locator('[data-technique=dead]')).toHaveCount(2)
    await deliver(page, { kind: 'library', items: [{ ...item, preview }] })
    await deliver(page, { kind: 'home', search: false })
    await expect(page.locator('.card .tab-fragment i').first()).toHaveText('0')
    await expect(page.locator('.card .tab-fragment i').nth(1)).toHaveText('X')
  })

test('多轨、MIDI、MusicXML、JSON 和坏文件恢复', async ({ page }, info) => {
  for (const kind of ['gp5', 'mid', 'json', 'musicxml']) {
    const source = bytes(
      'output/guitar/' +
        (kind === 'gp5' ? 'Style-Independent.gp5' : `video-assisted/Style-Video.${kind}`),
    )
    await deliver(page, {
      kind: 'load',
      item: sample(kind, kind, '真实样谱'),
      source,
      batch: false,
      ticket: kind,
    })
    if (kind === 'gp5') {
      await expect(page.getByLabel('显示音轨').locator('option')).toHaveCount(3)
      await page.getByLabel('显示音轨').selectOption('1')
      await expect
        .poll(() =>
          page.evaluate(
            () =>
              Reflect.get(window, 'messages').filter((m: { cmd: string }) => m.cmd === 'part')
                .length,
          ),
        )
        .toBe(2)
      const rows = await page.evaluate(
        () =>
          Reflect.get(window, 'messages')
            .filter((m: { cmd: string }) => m.cmd === 'part')
            .at(-1).notes,
      )
      expect(rows).toHaveLength(33)
      expect(rows.filter((row: number[]) => row[4] === 0)).toHaveLength(31)
      expect(rows.filter((row: number[]) => row[4] === 1)).toEqual([
        [61, 0.25, 1, 47, 1],
        [61.5, 0.25, 1, 47, 1],
      ])
    }
    if (kind === 'gp5' || kind === 'musicxml')
      await expect(page.locator('.reader-current')).toBeVisible()
    else await expect(page.locator('.reader-note').first()).toBeVisible()
    if (kind === 'musicxml' || kind === 'json')
      await expect(page.locator('.reader-chords')).toContainText('Bm')
    await page.screenshot({ path: info.outputPath(kind + '.png') })
  }
  await deliver(page, {
    kind: 'load',
    item: sample('bad', 'json', '损坏'),
    source: btoa('{}'),
    batch: false,
    ticket: 'bad',
  })
  await expect(page.getByRole('alert')).toContainText('无法读取')
  await expect(page.locator('.reader-current')).toBeVisible()
})
