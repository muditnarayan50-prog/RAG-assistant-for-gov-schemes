import { expect, test as base } from "@playwright/test";
import type { Page } from "@playwright/test";
import type { AnswerRequest, AnswerResponse, Capabilities, Citation, DiscoveredScheme } from "../src/types/answer";

// Every browser test fails on an uncaught client-side runtime error.
export const test = base.extend({
  page: async ({ page }, runFixture) => {
    const errors: string[] = [];
    page.on("pageerror", (error) => errors.push(error.message));
    await runFixture(page);
    expect(errors, "No browser runtime errors").toEqual([]);
  },
});
export { expect };

export const questionInput = (page: Page) => page.getByLabel("Your question about government schemes");

export async function ask(page: Page, question: string, language: "English" | "Hindi" = "English") {
  await questionInput(page).fill(question);
  await page.getByLabel("Answer language").selectOption(language);
  await page.getByRole("button", { name: "Find answer" }).click();
}

export function capabilities(groqAvailable = false): Capabilities {
  return {
    languages: ["English", "Hindi"],
    details: ["brief", "detailed"],
    providers: [{ id: "local", available: true }, { id: "groq", available: groqAvailable }],
    default_provider: "local",
    question_limit: 1000,
  };
}

export async function mockCapabilities(page: Page, groqAvailable = false) {
  await page.route("**/api/capabilities", (route) => route.fulfill({ json: capabilities(groqAvailable) }));
}

export function citation(index: number, overrides: Partial<Citation> = {}): Citation {
  return {
    index,
    citation_key: `pm-kisan::${index}`,
    chunk_id: `pm-kisan::${index}`,
    slug: "pm-kisan",
    scheme: "Pradhan Mantri Kisan Samman Nidhi (PM-KISAN)",
    section: index % 2 ? "Benefits" : "Eligibility",
    level: "Central",
    state: null,
    url: "https://www.myscheme.gov.in/schemes/pm-kisan",
    retrieved: "2026-12-03",
    score: 0.88,
    text: `PM-KISAN — ${index % 2 ? "Benefits" : "Eligibility"}\nExact mocked passage ${index}.`,
    ...overrides,
  };
}

export function directResponse(overrides: Partial<AnswerResponse["answer"]> = {}): AnswerResponse {
  return {
    request_id: "e2e-direct",
    question: "What are the benefits of PM-KISAN?",
    answer: {
      text: "**Financial benefit:** Eligible farmer families receive ₹6,000 per year in three instalments [1]. Eligibility conditions apply [2].",
      answer_mode: "direct",
      abstained: false,
      abstain_reason: null,
      best_score: 0.88,
      retrieved_chunks: 2,
      provider: "local",
      language: "English",
      resolved_question: { question_type: "named_scheme", slug: "pm-kisan", candidate_slugs: [], matched_tags: {}, raw_match: null },
      citations: [citation(1), citation(2)],
      discovered_schemes: null,
      ...overrides,
    },
  };
}

const schemeNames = [
  "Atal Pension Yojana",
  "Indira Gandhi National Old Age Pension Scheme",
  "Pradhan Mantri Vaya Vandana Yojana",
  "Senior Citizens Savings Scheme",
  "Rashtriya Vayoshri Yojana",
  "National Programme for Health Care of the Elderly",
  "Varishtha Pension Bima Yojana",
  "Indira Gandhi National Widow Pension Scheme",
  "Pradhan Mantri Shram Yogi Maan-dhan",
  "Assistance to Disabled Persons for Purchase/Fitting of Aids and Appliances (ADIP) – a deliberately long scheme name for wrapping QA",
];

export function discoveryResponse(): AnswerResponse {
  const citations: Citation[] = [];
  const schemes: DiscoveredScheme[] = schemeNames.map((name, schemeIndex) => {
    const slug = `scheme-${schemeIndex}`;
    const count = schemeIndex < 7 ? 2 : 1;
    const numbers = Array.from({ length: count }, () => {
      const index = citations.length + 1;
      citations.push(citation(index, {
        citation_key: `${slug}::${index}`,
        chunk_id: `${slug}::${index}`,
        slug,
        scheme: name,
        level: schemeIndex % 3 === 1 ? "State" : "Central",
        state: schemeIndex % 3 === 1 ? "Delhi" : null,
        text: `${name} — Benefits\nExact mocked discovery passage ${index}.`,
      }));
      return index;
    });
    return {
      slug,
      name,
      level: schemeIndex % 3 === 1 ? "State" : "Central",
      state: schemeIndex % 3 === 1 ? "Delhi" : null,
      score: 0.9 - schemeIndex / 100,
      sections: ["Benefits", "Eligibility"],
      url: `https://www.myscheme.gov.in/schemes/${slug}`,
      retrieved: "2026-12-03",
      citation_numbers: numbers,
      passages: numbers.map((number) => ({ chunk_id: `${slug}::${number}`, citation_numbers: [number] })),
    };
  });
  return {
    request_id: "e2e-discovery",
    question: "What schemes help senior citizens?",
    answer: {
      text: schemes.map((scheme) => `- ${scheme.name} [${scheme.citation_numbers[0]}]`).join("\n"),
      answer_mode: "list",
      abstained: false,
      abstain_reason: null,
      best_score: 0.9,
      retrieved_chunks: 17,
      provider: "local",
      language: "English",
      resolved_question: { question_type: "broad_group", slug: null, candidate_slugs: [], matched_tags: { beneficiary: ["senior-citizens"] }, raw_match: null },
      citations,
      discovered_schemes: schemes,
      discovery: { eligible_scheme_count: 10, scope_source: "reviewed_tags+global", truncated: false },
    },
  };
}

export async function mockAnswer(page: Page, response: AnswerResponse) {
  const requests: AnswerRequest[] = [];
  await page.route("**/api/answers", async (route) => {
    const request = route.request().postDataJSON() as AnswerRequest;
    requests.push(request);
    expect(request.provider, "Automated tests must never use a cloud provider").toBe("local");
    await route.fulfill({ json: response });
  });
  return requests;
}

export async function openDiscovery(page: Page) {
  const response = discoveryResponse();
  await mockCapabilities(page);
  await mockAnswer(page, response);
  await page.goto("/");
  await ask(page, response.question);
  await expect(page.locator("#discovery-title")).toBeVisible();
  return response;
}

export async function expectNoHorizontalOverflow(page: Page) {
  const sizes = await page.evaluate(() => ({ viewport: window.innerWidth, content: document.documentElement.scrollWidth }));
  expect(sizes.content, `Document width ${sizes.content}px must fit ${sizes.viewport}px viewport`).toBeLessThanOrEqual(sizes.viewport);
}
