import { expect, expectNoHorizontalOverflow, openDiscovery, test } from "./support";

const viewports = [
  { name: "desktop", width: 1440, height: 1000 },
  { name: "tablet", width: 768, height: 1024 },
  { name: "small mobile", width: 360, height: 800 },
  { name: "mobile", width: 390, height: 844 },
];

for (const viewport of viewports) {
  test(`${viewport.name} ${viewport.width}x${viewport.height}: long discovery results and source UI have no horizontal overflow`, async ({ page }, testInfo) => {
    await page.setViewportSize(viewport);
    await page.goto("/");
    await expectNoHorizontalOverflow(page);
    const response = await openDiscovery(page);
    await expect(page.locator(".scheme-card")).toHaveCount(10);
    await expectNoHorizontalOverflow(page);
    const longest = response.answer.discovered_schemes!.at(-1)!;
    await page.getByLabel("Filter schemes").fill(longest.name);
    await expect(page.getByRole("heading", { name: longest.name, exact: true })).toBeVisible();
    await expectNoHorizontalOverflow(page);
    await page.getByLabel("Filter schemes").fill("");
    await expect(page.locator(".scheme-card")).toHaveCount(10);

    if (viewport.width < 1200) {
      await page.getByRole("button", { name: "Sources", exact: true }).click();
      await expect(page.getByRole("dialog", { name: "Sources" })).toBeVisible();
      await expectNoHorizontalOverflow(page);
      await page.keyboard.press("Escape");
    } else {
      await expect(page.locator(".desktop-sources")).toBeVisible();
      await expect(page.locator(".desktop-sources .source-item")).toHaveCount(17);
    }
    await testInfo.attach(`${viewport.name}-discovery`, {
      body: await page.screenshot({ fullPage: true }),
      contentType: "image/png",
    });
  });
}
