import { expect, test } from '@playwright/test'

const options = {
  mode: 'auto',
  tuning: [64, 59, 55, 50, 45, 40],
  capo: 0,
  bpm: null,
  meter: 4,
  offset: null,
  separate: false,
  video_offset: null,
  corners: [],
  reference_fret: 0,
  span: 12,
  section: null,
}
const project = {
  id: 'stems',
  title: '分轨示例',
  video: 0,
  paired: 0,
  updated: 1,
  status: 'ready',
  progress: 100,
  message: '完成',
  duration: 30,
  playhead: 0,
  rev: 0,
  pending: 0,
  options,
  score: null,
  assets: ['original.m4a', 'guitar.flac', 'lead.flac', 'overdub.flac', 'backing.flac'],
  history: [],
  stem_warnings: ['左右声道接近'],
}

test('分轨作品可试听、下载并选择音轨生成乐谱', async ({ page }) => {
  let body: Record<string, unknown> | undefined
  await page.route('**/api/**', async (route) => {
    const url = new URL(route.request().url())
    if (url.pathname.endsWith('/retry')) {
      body = route.request().postDataJSON()
      await route.fulfill({ json: {} })
    } else if (url.pathname === '/api/projects/stems') await route.fulfill({ json: project })
    else if (url.pathname === '/api/status') await route.fulfill({ json: { layer_model: true } })
    else await route.fulfill({ json: [] })
  })
  await page.goto('/#stems')
  await expect(page.getByText('左右声道接近')).toBeVisible()
  await page.getByLabel('试听音轨').selectOption('backing.flac')
  await expect(page.locator('audio')).toHaveAttribute(
    'src',
    '/api/projects/stems/media/backing.flac',
  )
  await expect(page.getByRole('link', { name: '下载合并吉他' })).toHaveAttribute(
    'href',
    '/api/projects/stems/media/guitar.flac',
  )
  await page.getByLabel('转谱音轨').selectOption('overdub')
  await page.getByRole('button', { name: '生成吉他谱' }).click()
  await expect
    .poll(() => body)
    .toMatchObject({ track: 'overdub', separate: true, stems_only: false, section: null })
})

test('真实分轨、循环切换、下载及分声部版本', async ({ page }, info) => {
  const clip = process.env.STUDIO_STEM_MEDIA
  test.skip(!clip, '设置 STUDIO_STEM_MEDIA 指向含主奏的音频或视频，需完整分轨模型')
  test.setTimeout(420000)
  const button = (name: string) => page.getByRole('button', { name, exact: true })
  await page.goto('/')
  await page.locator('input[type=file]').first().setInputFiles(clip!)
  await button('仅分离音轨').click()
  await expect(page.getByLabel('转谱音轨')).toHaveCount(0)
  await button('开始分离音轨').click()
  await expect(button('试听主奏吉他')).toBeVisible({ timeout: 210000 })
  const endpoint = '/api/projects/' + new URL(page.url()).hash.slice(1)
  const detail = async () => (await page.request.get(endpoint)).json()
  expect((await detail()).score).toBeNull()
  await expect(page.locator('.stem-row a[download$=".flac"]')).toHaveCount(9)
  await page.setViewportSize({ width: 390, height: 844 })
  await page.screenshot({ path: info.outputPath('stems.png'), fullPage: true })
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390)
  await page.getByLabel('播放速度').selectOption('0.75')
  await page.getByLabel('循环播放').check()
  await button('试听主奏吉他').click()
  const playing = () =>
    page.waitForFunction(() => {
      const a = document.querySelector('audio')
      return a && !a.paused && !a.seeking && a.readyState >= 2 && a.currentTime > 0.05
    })
  await playing()
  const audio = page.locator('audio')
  const target = await audio.evaluate((a) => (a.currentTime = a.duration / 2))
  await playing()
  await page.getByLabel('试听音轨', { exact: true }).selectOption('overdub.flac')
  await expect(audio).toHaveAttribute('src', endpoint + '/media/overdub.flac')
  await playing()
  expect(await audio.evaluate((a) => a.currentTime)).toBeGreaterThanOrEqual(target - 0.05)
  expect(await audio.evaluate((a) => [a.playbackRate, a.loop])).toEqual([0.75, true])
  const download = page.waitForEvent('download')
  await page.getByRole('link', { name: '下载去主奏伴奏' }).click()
  expect(await (await download).failure()).toBeNull()
  await page.setViewportSize({ width: 1440, height: 900 })
  await page.getByLabel('转谱音轨').selectOption('lead')
  await button('生成吉他谱').click()
  await expect(page.getByLabel('播放音轨')).toBeVisible({ timeout: 130000 })
  const lead = await detail()
  expect(lead.score.track).toBe('lead')
  await button('练习').click()
  await button('试听主奏吉他').click()
  await playing()
  await button('暂停主奏吉他').click()
  await button('选择音轨重新生成乐谱').click()
  await page.getByLabel('转谱音轨').selectOption('overdub')
  await button('重新分析').click()
  await expect.poll(async () => (await detail()).pending, { timeout: 65000 }).toBe(2)
  const after = await detail()
  expect(after.score).toEqual(lead.score)
  expect(after.history.map((v: { track: string }) => v.track)).toEqual(['overdub', 'lead'])
})
