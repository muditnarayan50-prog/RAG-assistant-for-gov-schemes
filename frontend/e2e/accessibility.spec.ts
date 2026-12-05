import AxeBuilder from "@axe-core/playwright";
import type { Page } from "@playwright/test";
import { directResponse, expect, mockAnswer, mockCapabilities, openDiscovery, questionInput, test } from "./support";

async function expectAutomatedA11yChecks(page: Page) {
  const result = await new AxeBuilder({ page })
    .withTags(["wcag2a", "wcag2b", "wcag21a", "wcag21aa"])
    .analyze();
  expect(result.violations.map((violation) => ({
    id: violation.id,
    impact: violation.impact,
    help: violation.help,
    nodes: violation.nodes.map((node) => ({ target: node.target, failure: node.failureSummary })),
  })), "Automated accessibility checks (not a full WCAG audit)").toEqual([]);
}

test("initial form has no automatically detectable WCAG A/AA violations and validates empty input", async ({ page }) => {
  await mockCapabilities(page);
  await page.goto("/");
  await expectAutomatedA11yChecks(page);
  await page.getByRole("button", { name: "Find answer" }).click();
  await expect(page.getByRole("alert")).toHaveText("Enter a question to continue.");
  await expect(questionInput(page)).toBeFocused();
  await expect(questionInput(page)).toHaveAttribute("aria-invalid", "true");
});

test("discovery, exact source passages and long labels have no automatically detectable WCAG A/AA violations", async ({ page }) => {
  await openDiscovery(page);
  await expectAutomatedA11yChecks(page);
});

test("settings dialog traps focus, supports Escape and restores keyboard focus", async ({ page }) => {
  await mockCapabilities(page);
  await page.goto("/");
  const opener = page.getByRole("button", { name: "Open settings" });
  await opener.focus();
  await page.keyboard.press("Enter");
  const dialog = page.getByRole("dialog", { name: "Settings" });
  await expect(dialog).toBeVisible();
  await expect(dialog.getByRole("button", { name: "Close settings" })).toBeFocused();
  await page.keyboard.press("Shift+Tab");
  await expect(dialog.getByRole("button", { name: "Done" })).toBeFocused();
  await page.keyboard.press("Tab");
  await expect(dialog.getByRole("button", { name: "Close settings" })).toBeFocused();
  await page.keyboard.press("Escape");
  await expect(dialog).toHaveCount(0);
  await expect(opener).toBeFocused();
});

test("mobile source dialog selects exact passages, traps focus and restores source-button focus", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await mockCapabilities(page);
  const response = directResponse();
  await mockAnswer(page, response);
  await page.goto("/");
  await questionInput(page).fill(response.question);
  await page.getByRole("button", { name: "Find answer" }).click();
  const opener = page.getByRole("button", { name: "Sources", exact: true });
  await opener.focus();
  await page.keyboard.press("Enter");
  const dialog = page.getByRole("dialog", { name: "Sources" });
  await expect(dialog).toBeVisible();
  await expect(dialog.getByRole("button", { name: "Close sources" })).toBeFocused();
  const second = response.answer.citations[1];
  await dialog.getByRole("button", { name: `Show source passage ${second.index}:` }).click();
  await expect(dialog.locator(".source-item.is-selected .source-passage")).toHaveText(second.text);
  await expectAutomatedA11yChecks(page);
  await page.keyboard.press("Escape");
  await expect(dialog).toHaveCount(0);
  await expect(opener).toBeFocused();
});
