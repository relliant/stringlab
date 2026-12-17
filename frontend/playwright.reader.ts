import { defineConfig } from '@playwright/test'

export default defineConfig({
  testDir: './reader-e2e',
  workers: 1,
  use: {
    launchOptions: {
      executablePath: process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH,
      args: ['--allow-file-access-from-files'],
    },
    viewport: { width: 1250, height: 850 },
    screenshot: 'only-on-failure',
  },
})
