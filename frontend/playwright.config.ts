import { defineConfig } from "@playwright/test";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const baseURL = process.env.E2E_BASE_URL ?? "http://127.0.0.1:8001";

export default defineConfig({
  testDir: "./e2e",
  testMatch: "**/*.spec.ts",
  // Live local answers share one Ollama generator; do not run them concurrently.
  workers: 1,
  fullyParallel: false,
  timeout: 360_000,
  expect: { timeout: 20_000 },
  reporter: "list",
  outputDir: resolve(here, "..", "scratch", "playwright-results"),
  use: {
    baseURL,
    browserName: "chromium",
    viewport: { width: 1440, height: 1000 },
    actionTimeout: 20_000,
    navigationTimeout: 30_000,
    screenshot: "only-on-failure",
    // Keeping the short serial run's traces avoids Windows cleanup races during teardown.
    trace: "on",
  },
  webServer: process.env.E2E_BASE_URL ? undefined : {
    command: `${process.env.PYTHON ?? "python"} -m uvicorn api:app --host 127.0.0.1 --port 8001`,
    cwd: resolve(here, ".."),
    url: `${baseURL}/api/health`,
    reuseExistingServer: !process.env.CI,
    timeout: 30_000,
  },
});
