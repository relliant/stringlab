import { expect, test } from '@playwright/test'
import { readFile } from 'node:fs/promises'
import type { Detail, Note } from '../src/music'

test('同弦击勾弦连续编辑、保护来源和 GP5 连线', async ({ page }, info) => {
  const btn = (name: string) => page.getByRole('button', { name, exact: true })
  const errors: string[] = []
  page.on('pageerror', (e) => errors.push(e.message))
  await page.goto('/')
  await btn('试用合成示例').click()
  await expect(page.locator('.needle')).toBeVisible({ timeout: 35000 })
  const path = '/api/projects/' + new URL(page.url()).hash.slice(1)
  const detail = async (): Promise<Detail> => (await page.request.get(path)).json()
  const score = (await detail()).score!
  const notes: Note[] = [5, 7, 5].map((fret, i) => ({
    ...score.notes[0],
    id: `test${i}`,
    pitch: 55 + fret,
    string: 3,
    fret,
    beat: i + 1,
    length: 1,
    start: ((i + 1) * 60) / score.bpm,
    end: ((i + 2) * 60) / score.bpm,
    technique: null,
    legato_from: null,
    technique_confidence: null,
  }))
  expect(
    (await page.request.put(path + '/score?base=1', { data: { ...score, notes } })).ok(),
  ).toBeTruthy()
  await page.reload()
  await expect(page.locator('.needle')).toBeVisible()
  const select = async (i: number) => {
    if (!(await page.locator('.note-list').isVisible())) await btn('音符').click()
    await page.locator('.note-list button').nth(i).click()
  }
  const technique = page.getByLabel('演奏技巧')
  await select(1)
  await technique.selectOption('pull')
  await expect(page.getByText(/勾弦目标品位须低于/)).toBeVisible()
  await expect(btn('保存并锁定')).toBeDisabled()
  await technique.selectOption('hammer')
  await expect(page.getByText(/3 弦 5h7 · 来源/)).toBeVisible()
  await btn('保存并锁定').click()
  await expect(page.locator('.saved')).toContainText('v3')
  await select(2)
  await technique.selectOption('pull')
  await expect(page.getByText(/3 弦 7p5 · 来源/)).toBeVisible()
  await btn('保存并锁定').click()
  await expect(page.locator('.saved')).toContainText('v4')
  const connected = (await detail()).score!
  expect(connected.notes.map((n) => n.legato_from)).toEqual([null, 'test0', 'test1'])
  await page.locator('[title="撤销"]').click()
  await expect.poll(async () => (await detail()).score!.notes[2].technique).toBeNull()
  await page.locator('[title="重做"]').click()
  await expect.poll(async () => (await detail()).score).toEqual(connected)
  await page.reload()
  await expect(page.locator('.needle')).toBeVisible()
  await select(0)
  await page.locator('[title="删除音符"]').click()
  await expect(page.getByText(/破坏原有击勾弦连接/)).toBeVisible()
  expect((await detail()).score).toEqual(connected)
  await page.locator('[title="关闭"]').click()
  await select(2)
  await expect(page.getByText(/3 弦 7p5 · 来源/)).toBeVisible()
  await page.screenshot({ path: info.outputPath('connected.png'), animations: 'disabled' })
  await page.locator('[title="关闭"]').click()
  await page.evaluate(() => {
    const ramps: number[][] = []
    Object.assign(window, { ramps })
    const original = AudioContext.prototype.createOscillator
    AudioContext.prototype.createOscillator = function () {
      const oscillator = original.call(this)
      const values: number[] = []
      ramps.push(values)
      const frequency = oscillator.frequency
      const ramp = frequency.linearRampToValueAtTime.bind(frequency)
      frequency.linearRampToValueAtTime = (value, at) => {
        values.push(Math.round(value))
        return ramp(value, at)
      }
      return oscillator
    }
  })
  await btn('谱音').click()
  await page.getByLabel('播放进度').press('Home')
  await btn('播放').click()
  await expect
    .poll(async () => Number(await page.getByLabel('播放进度').inputValue()))
    .toBeGreaterThan(2.7)
  await btn('暂停').click()
  expect(await page.evaluate(() => Reflect.get(window, 'ramps'))).toEqual([[294, 262]])
  await btn('导出').click()
  const download = page.waitForEvent('download')
  await btn('Guitar Pro 5').click()
  const { importer } = await import('@coderline/alphatab')
  const gp = importer.ScoreLoader.loadScoreFromBytes(await readFile(await (await download).path()))
  const played = gp.tracks[0].staves[0].bars.flatMap((b) =>
    b.voices[0].beats.flatMap((beat) => beat.notes),
  )
  expect(
    played.filter((n) => n.isHammerPullOrigin).map((n) => [n.fret, n.hammerPullDestination?.fret]),
  ).toEqual([
    [5, 7],
    [7, 5],
  ])
  expect(errors).toEqual([])
})
