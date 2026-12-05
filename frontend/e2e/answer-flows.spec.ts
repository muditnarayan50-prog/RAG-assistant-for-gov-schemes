import type { AnswerResponse } from "../src/types/answer";
import { ask, directResponse, expect, mockCapabilities, questionInput, test } from "./support";

// These four flows use the real API and local Ollama only. They never select Groq.
test.describe("real local answer flows", () => {
  test("direct PM-KISAN answer has Markdown, working citations and exact sources", async ({ page }) => {
    const responsePromise = page.waitForResponse((response) => response.url().includes("/api/answers"), { timeout: 300_000 });
    await page.goto("/");
    await expect(page.locator(".result-section")).toHaveCount(0);
    await ask(page, "What are the benefits of PM-KISAN?");
    const response = await responsePromise;
    expect(response.status()).toBe(200);
    const payload = await response.json() as AnswerResponse;
    expect(payload.answer.abstained).toBe(false);
    expect(payload.answer.answer_mode).toBe("direct");
    expect(payload.answer.provider).toBe("local");
    expect(payload.answer.citations.length).toBeGreaterThan(0);

    const article = page.getByRole("article", { name: "Answer" });
    await expect(article).toBeVisible({ timeout: 300_000 });
    await expect(article).toContainText("PM-KISAN");
    await expect(article).toHaveAttribute("lang", "en");
    const textSegments = payload.answer.text.split(/\s*\[\d+\]/).map((segment) => segment.replace(/\*\*/g, "").trim()).filter(Boolean);
    for (const segment of textSegments) {
      await expect(article.locator(".answer-body")).toContainText(segment);
    }
    await expect(article.locator("script")).toHaveCount(0);
    for (const source of payload.answer.citations) {
      await expect(article.getByRole("button", { name: `View source ${source.index}:` })).toBeVisible();
    }
    const selected = payload.answer.citations[1] ?? payload.answer.citations[0];
    await article.getByRole("button", { name: `View source ${selected.index}:` }).click();
    await expect(page.locator(".desktop-sources .source-item.is-selected .source-passage")).toHaveText(selected.text);
    const official = page.locator(".desktop-sources .official-link");
    await expect(official).toHaveAttribute("href", selected.url);
    await expect(official).toHaveAttribute("target", "_blank");
    await expect(official).toHaveAttribute("rel", "noreferrer");
  });

  test("broad senior discovery returns 10 cards, every citation, filters and exact passages", async ({ page }) => {
    const responsePromise = page.waitForResponse((response) => response.url().includes("/api/answers"), { timeout: 300_000 });
    await page.goto("/");
    await ask(page, "What schemes help senior citizens?");
    const response = await responsePromise;
    expect(response.status()).toBe(200);
    const payload = await response.json() as AnswerResponse;
    expect(payload.answer.answer_mode).toBe("list");
    expect(payload.answer.discovered_schemes).toHaveLength(10);
    expect(payload.answer.citations.length).toBeGreaterThanOrEqual(10);
    const schemes = payload.answer.discovered_schemes!;

    await expect(page.locator("#discovery-title")).toBeVisible({ timeout: 300_000 });
    await expect(page.locator(".scheme-card")).toHaveCount(10);
    await expect(page.locator(".result-count")).toHaveText("10 of 10");
    await expect(page.locator(".desktop-sources .source-item")).toHaveCount(payload.answer.citations.length);
    expect(schemes.some((scheme) => scheme.citation_numbers.length > 1)).toBe(true);
    for (const scheme of schemes) {
      const card = page.locator(".scheme-card").filter({ has: page.getByRole("heading", { name: scheme.name, exact: true }) });
      await expect(card).toHaveCount(1);
      for (const number of scheme.citation_numbers) {
        await expect(card.getByRole("button", { name: `View source ${number}:` })).toHaveCount(1);
      }
    }

    const multi = schemes.find((scheme) => scheme.citation_numbers.length > 1)!;
    const number = multi.citation_numbers[1];
    const source = payload.answer.citations.find((item) => item.index === number)!;
    await page.locator(".scheme-card").filter({ hasText: multi.name }).getByRole("button", { name: `View source ${number}:` }).click();
    await expect(page.locator(".desktop-sources .source-item.is-selected .source-passage")).toHaveText(source.text);

    const centralCount = schemes.filter((scheme) => scheme.level === "Central").length;
    await page.getByRole("button", { name: "Central", exact: true }).click();
    await expect(page.locator(".scheme-card")).toHaveCount(centralCount);
    await page.getByRole("button", { name: "All", exact: true }).click();
    await page.getByLabel("Filter schemes").fill("definitely no matching scheme");
    await expect(page.getByRole("heading", { name: "No schemes match these filters" })).toBeVisible();
    await page.getByRole("button", { name: "Reset filters" }).click();
    await expect(page.locator(".scheme-card")).toHaveCount(10);

    const longest = schemes.toSorted((a, b) => b.name.length - a.name.length)[0];
    await page.getByLabel("Filter schemes").fill(longest.name);
    await expect(page.locator(".scheme-card")).toHaveCount(1);
    await expect(page.getByRole("heading", { name: longest.name, exact: true })).toBeVisible();
  });

  test("Hindi broad discovery preserves Hindi request context and mobile source dialog", async ({ page }) => {
    await page.setViewportSize({ width: 390, height: 844 });
    const question = "वरिष्ठ नागरिकों के लिए योजनाएं बताइए";
    const responsePromise = page.waitForResponse((response) => response.url().includes("/api/answers"), { timeout: 300_000 });
    await page.goto("/");
    await ask(page, question, "Hindi");
    const response = await responsePromise;
    expect(response.status()).toBe(200);
    const payload = await response.json() as AnswerResponse;
    expect(payload.answer.answer_mode).toBe("list");
    expect(payload.answer.discovered_schemes).toHaveLength(10);
    await expect(page.locator("#discovery-title")).toBeVisible({ timeout: 300_000 });
    await expect(page.locator(".scheme-card")).toHaveCount(10);
    await expect(page.locator(".result-heading p")).toHaveText(question);
    await expect(page.locator(".result-heading p")).toHaveAttribute("lang", "hi");
    const source = payload.answer.citations[0];
    await page.getByRole("button", { name: "Sources", exact: true }).click();
    const dialog = page.getByRole("dialog", { name: "Sources", exact: true });
    await expect(dialog).toBeVisible();
    await expect(dialog.locator(".source-item.is-selected .source-passage")).toHaveText(source.text);
    await page.getByRole("button", { name: "Close sources" }).click();
    await expect(dialog).toHaveCount(0);
  });

  test("Sukanya low-evidence question abstains without invented scheme cards", async ({ page }) => {
    const responsePromise = page.waitForResponse((response) => response.url().includes("/api/answers"), { timeout: 300_000 });
    await page.goto("/");
    await ask(page, "What is the eligibility for Sukanya Samriddhi Yojana?");
    const response = await responsePromise;
    expect(response.status()).toBe(200);
    const payload = await response.json() as AnswerResponse;
    expect(payload.answer.abstained).toBe(true);
    await expect(page.getByRole("heading", { name: "We could not find enough supporting information" })).toBeVisible({ timeout: 300_000 });
    await expect(page.locator(".scheme-card")).toHaveCount(0);
    await expect(page.locator(".source-panel")).toHaveCount(0);
    await expect(page.locator(".localized-not-found")).toContainText(payload.answer.text);
    await page.getByRole("button", { name: "Edit question" }).click();
    await expect(questionInput(page)).toBeFocused();
    await expect(questionInput(page)).toHaveValue("What is the eligibility for Sukanya Samriddhi Yojana?");
  });
});

test.describe("request and settings behavior (mocked API)", () => {
  test("settings gate cloud behind an explicit warning and reload resets to local", async ({ page }) => {
    await mockCapabilities(page, true);
    let cloudRequests = 0;
    await page.route("**/api/answers", (route) => {
      cloudRequests += 1;
      return route.abort();
    });
    await page.goto("/");
    await page.getByRole("button", { name: "Open settings" }).click();
    const dialog = page.getByRole("dialog", { name: "Settings" });
    await expect(dialog).toBeVisible();
    await page.getByText("Groq cloud", { exact: true }).click();
    await expect(dialog.getByRole("note")).toContainText("Cloud mode sends your question and retrieved passages to Groq");
    await page.getByRole("button", { name: "Done" }).click();
    await expect(page.locator(".submit-cloud-warning")).toContainText("Do not enter sensitive or personal information");
    await expect(page.locator(".privacy-pill")).toHaveText("Cloud mode");
    expect(cloudRequests).toBe(0);

    await page.reload();
    await expect(page.locator(".privacy-pill")).toHaveText("Local & private");
    await expect(page.locator(".submit-cloud-warning")).toHaveCount(0);
    await page.getByRole("button", { name: "Open settings" }).click();
    await expect(page.locator('input[name="provider"][value="local"]')).toBeChecked();
    expect(cloudRequests).toBe(0);
  });

  test("unconfigured Groq is disabled and language preference persists", async ({ page }) => {
    await mockCapabilities(page, false);
    await page.goto("/");
    await page.getByRole("button", { name: "Open settings" }).click();
    await expect(page.locator('input[name="provider"][value="groq"]')).toBeDisabled();
    const dialog = page.getByRole("dialog", { name: "Settings" });
    await dialog.getByText("Hindi", { exact: true }).click();
    await page.getByRole("button", { name: "Done" }).click();
    await page.reload();
    await expect(page.getByLabel("Answer language")).toHaveValue("Hindi");
    await expect(page.getByText("Detailed answer", { exact: true })).toBeVisible();
    await expect(page.locator(".detail-switch")).toHaveCount(0);
  });

  test("retry preserves the request, stop explains cancellation, and retry can succeed", async ({ page }) => {
    await mockCapabilities(page);
    const question = "A local question retained after failure";
    let attempts = 0;
    let releasePending!: () => void;
    const pending = new Promise<void>((resolve) => { releasePending = resolve; });
    await page.route("**/api/answers", async (route) => {
      attempts += 1;
      expect(route.request().postDataJSON()).toMatchObject({ question, provider: "local", language: "English", detail: "detailed" });
      if (attempts === 1) {
        await route.fulfill({ status: 503, json: { request_id: "retryable-1", error: { code: "model_unavailable", message: "Local model unavailable in this mocked test.", retryable: true } } });
      } else if (attempts === 2) {
        await pending;
        await route.fulfill({ json: directResponse() });
      } else {
        await route.fulfill({ json: directResponse() });
      }
    });
    await page.goto("/");
    await ask(page, question);
    await expect(page.getByRole("alert")).toContainText("Local model unavailable in this mocked test.");
    await expect(questionInput(page)).toHaveValue(question);
    await page.getByRole("button", { name: "Retry", exact: true }).click();
    await expect(page.getByRole("button", { name: "Stop", exact: true })).toBeVisible();
    await page.getByRole("button", { name: "Stop", exact: true }).click();
    await expect(page.getByRole("status")).toContainText("Answer request stopped.");
    await expect(page.getByRole("status")).toContainText("may not immediately stop local Ollama computation");
    await expect(questionInput(page)).toHaveValue(question);
    releasePending();
    await page.getByRole("button", { name: "Try again", exact: true }).click();
    await expect(page.getByRole("article", { name: "Answer" })).toBeVisible();
    expect(attempts).toBe(3);
  });
});
