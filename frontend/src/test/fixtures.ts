import type { AnswerResponse, Capabilities } from "../types/answer";

export const directCitation = {
  index: 1,
  citation_key: "pm-kisan::0",
  chunk_id: "pm-kisan::0",
  slug: "pm-kisan",
  scheme: "PM-KISAN",
  section: "Benefits",
  level: "Central",
  state: null,
  url: "https://www.myscheme.gov.in/schemes/pm-kisan",
  retrieved: "2026-12-03",
  score: 0.88,
  text: "PM-KISAN — Benefits\nExact benefit passage.",
};

export const secondCitation = {
  ...directCitation,
  index: 2,
  citation_key: "pm-kisan::1",
  chunk_id: "pm-kisan::1",
  section: "Eligibility",
  score: 0.79,
  text: "PM-KISAN — Eligibility\nExact eligibility passage.",
};

export function directResponse(): AnswerResponse {
  return {
    request_id: "direct-request",
    question: "What are PM-KISAN benefits?",
    answer: {
      text: "**Benefit:** ₹6,000 per year [1]. Eligibility is defined separately [2]. <script>not rendered</script> [details](javascript:alert(1))",
      answer_mode: "direct",
      abstained: false,
      abstain_reason: null,
      best_score: 0.88,
      retrieved_chunks: 2,
      provider: "local",
      language: "English",
      resolved_question: {
        question_type: "named_scheme",
        slug: "pm-kisan",
        candidate_slugs: [],
        matched_tags: {},
        raw_match: "pm-kisan",
      },
      citations: [directCitation, secondCitation],
      discovered_schemes: null,
    },
  };
}

export function discoveryResponse(): AnswerResponse {
  return {
    request_id: "list-request",
    question: "What schemes help senior citizens?",
    answer: {
      text: "- Senior Pension (State) — Benefits [4] [7]\n- Atal Pension (Central) — Overview [1]",
      answer_mode: "list",
      abstained: false,
      abstain_reason: null,
      best_score: 0.84,
      retrieved_chunks: 3,
      provider: "local",
      language: "English",
      resolved_question: {
        question_type: "broad_group",
        slug: null,
        candidate_slugs: [],
        matched_tags: { beneficiary: ["senior-citizens"] },
        raw_match: null,
      },
      citations: [
        { ...directCitation, index: 1, citation_key: "atal::0", chunk_id: "atal::0", scheme: "Atal Pension", section: "Overview", text: "Atal exact passage." },
        { ...directCitation, index: 4, citation_key: "senior::0", chunk_id: "senior::0", scheme: "Senior Pension", level: "State", state: "Delhi", text: "Senior exact benefits passage." },
        { ...directCitation, index: 7, citation_key: "senior::1", chunk_id: "senior::1", scheme: "Senior Pension", level: "State", state: "Delhi", section: "Eligibility", text: "Senior exact eligibility passage." },
      ],
      discovered_schemes: [
        {
          slug: "senior-pension",
          name: "Senior Pension",
          level: "State",
          state: "Delhi",
          score: 0.84,
          sections: ["Benefits", "Eligibility"],
          url: "https://www.myscheme.gov.in/schemes/senior-pension",
          retrieved: "2026-12-03",
          citation_numbers: [4, 7],
          passages: [
            { chunk_id: "senior::0", citation_numbers: [4] },
            { chunk_id: "senior::1", citation_numbers: [7] },
          ],
        },
        {
          slug: "atal-pension",
          name: "Atal Pension",
          level: "Central",
          state: null,
          score: 0.78,
          sections: ["Overview"],
          url: "https://www.myscheme.gov.in/schemes/atal-pension",
          retrieved: "2026-12-03",
          citation_numbers: [1],
          passages: [{ chunk_id: "atal::0", citation_numbers: [1] }],
        },
      ],
      discovery: {
        eligible_scheme_count: 10,
        scope_source: "reviewed_tags+global",
        truncated: false,
      },
    },
  };
}

export const localCapabilities: Capabilities = {
  languages: ["English", "Hindi"],
  details: ["brief", "detailed"],
  providers: [{ id: "local", available: true }, { id: "groq", available: false }],
  default_provider: "local",
  question_limit: 1000,
};
