import { defineConfig } from '@playwright/test'
import { existsSync } from 'node:fs'

export default defineConfig({
  testDir: 'tests',
  testMatch: '**/*.spec.ts',
  timeout: 120000,
  workers: 1,
  reporter: 'list',
  use: {
    baseURL: 'http://127.0.0.1:8798',
    locale: 'zh-CN',
    viewport: { width: 1440, height: 940 },
    screenshot: 'only-on-failure',
    launchOptions: {
      executablePath:
        process.env.STUDIO_CHROME ||
        (existsSync('/usr/bin/google-chrome') ? '/usr/bin/google-chrome' : undefined),
    },
  },
  webServer: {
    command: 'node launch.mjs --test-server',
    url: 'http://127.0.0.1:8798/api/bootstrap',
    reuseExistingServer: false,
    timeout: 60000,
    gracefulShutdown: { signal: 'SIGINT', timeout: 4000 },
  },
})
