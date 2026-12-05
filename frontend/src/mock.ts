export type Citation = {
  index: number;
  scheme: string;
  section: string;
  level: string;
  state?: string;
  url: string;
  retrieved: string;
  score: number;
  excerpt: string;
};

export type Scheme = {
  slug: string;
  name: string;
  level: string;
  state?: string;
  section: string;
  citation: number;
};

export const discoveryQuestion = "What schemes help senior citizens?";

export const discoverySchemes: Scheme[] = [
  {
    slug: "atal-pension-yojana",
    name: "Atal Pension Yojana",
    level: "Central",
    section: "Overview",
    citation: 1,
  },
  {
    slug: "ignoaps",
    name: "Indira Gandhi National Old Age Pension Scheme",
    level: "Central",
    section: "Benefits",
    citation: 2,
  },
  {
    slug: "pm-vaya-vandana",
    name: "Pradhan Mantri Vaya Vandana Yojana",
    level: "Central",
    section: "Eligibility",
    citation: 3,
  },
  {
    slug: "rashtriya-vayoshri",
    name: "Rashtriya Vayoshri Yojana",
    level: "Central",
    section: "Benefits",
    citation: 4,
  },
  {
    slug: "scss",
    name: "Senior Citizens' Savings Scheme",
    level: "Central",
    section: "Overview",
    citation: 5,
  },
  {
    slug: "varishtha-pension",
    name: "Varishtha Pension Bima Yojana",
    level: "Central",
    section: "How to apply",
    citation: 6,
  },
  {
    slug: "annapurna",
    name: "Annapurna Scheme",
    level: "Central",
    section: "Benefits",
    citation: 7,
  },
  {
    slug: "delhi-old-age-pension",
    name: "Old Age Pension Scheme",
    level: "State",
    state: "Delhi",
    section: "Eligibility",
    citation: 8,
  },
  {
    slug: "maharashtra-old-age-pension",
    name: "Sanjay Gandhi Niradhar Anudan Yojana",
    level: "State",
    state: "Maharashtra",
    section: "Documents required",
    citation: 9,
  },
  {
    slug: "up-old-age-pension",
    name: "Old Age Pension Scheme",
    level: "State",
    state: "Uttar Pradesh",
    section: "How to apply",
    citation: 10,
  },
];

export const discoveryCitations: Citation[] = [
  {
    index: 1,
    scheme: "Atal Pension Yojana",
    section: "Overview",
    level: "Central",
    url: "https://www.myscheme.gov.in/",
    retrieved: "2026-12-03",
    score: 0.84,
    excerpt:
      "A pension-focused scheme for eligible workers. This sample excerpt demonstrates how retrieved official text will appear in the source panel.",
  },
  {
    index: 2,
    scheme: "Indira Gandhi National Old Age Pension Scheme",
    section: "Benefits",
    level: "Central",
    url: "https://www.myscheme.gov.in/",
    retrieved: "2026-12-03",
    score: 0.81,
    excerpt:
      "The source panel will show the exact retrieved passage, its scheme, section, URL, and retrieval date after the FastAPI connection is added.",
  },
  {
    index: 3,
    scheme: "Pradhan Mantri Vaya Vandana Yojana",
    section: "Eligibility",
    level: "Central",
    url: "https://www.myscheme.gov.in/",
    retrieved: "2026-12-03",
    score: 0.79,
    excerpt:
      "A sample source passage for the eligibility section. Live mode will use only text returned by the local retrieval pipeline.",
  },
  {
    index: 4,
    scheme: "Rashtriya Vayoshri Yojana",
    section: "Benefits",
    level: "Central",
    url: "https://www.myscheme.gov.in/",
    retrieved: "2026-12-03",
    score: 0.76,
    excerpt:
      "Sample passage preview for a benefits result. Citation numbers remain attached to this scheme only.",
  },
  {
    index: 5,
    scheme: "Senior Citizens' Savings Scheme",
    section: "Overview",
    level: "Central",
    url: "https://www.myscheme.gov.in/",
    retrieved: "2026-12-03",
    score: 0.74,
    excerpt:
      "Sample overview passage. The production source panel will preserve the complete passage selected during answer generation.",
  },
  {
    index: 6,
    scheme: "Varishtha Pension Bima Yojana",
    section: "How to apply",
    level: "Central",
    url: "https://www.myscheme.gov.in/",
    retrieved: "2026-12-03",
    score: 0.72,
    excerpt:
      "Sample application-process passage for interface preview. The official link opens separately from citation navigation.",
  },
  {
    index: 7,
    scheme: "Annapurna Scheme",
    section: "Benefits",
    level: "Central",
    url: "https://www.myscheme.gov.in/",
    retrieved: "2026-12-03",
    score: 0.7,
    excerpt:
      "Sample benefits passage used to preview source reading at the intended text size and line length.",
  },
  {
    index: 8,
    scheme: "Old Age Pension Scheme",
    section: "Eligibility",
    level: "State",
    state: "Delhi",
    url: "https://www.myscheme.gov.in/",
    retrieved: "2026-12-03",
    score: 0.68,
    excerpt:
      "Sample state-scheme eligibility passage. State and level labels are rendered from structured scheme metadata.",
  },
  {
    index: 9,
    scheme: "Sanjay Gandhi Niradhar Anudan Yojana",
    section: "Documents required",
    level: "State",
    state: "Maharashtra",
    url: "https://www.myscheme.gov.in/",
    retrieved: "2026-12-03",
    score: 0.66,
    excerpt:
      "Sample document-requirements passage. Long scheme names wrap without being truncated.",
  },
  {
    index: 10,
    scheme: "Old Age Pension Scheme",
    section: "How to apply",
    level: "State",
    state: "Uttar Pradesh",
    url: "https://www.myscheme.gov.in/",
    retrieved: "2026-12-03",
    score: 0.64,
    excerpt:
      "Sample state application-process passage, used to demonstrate the tenth discovery citation.",
  },
];

export const directQuestion = "What are the benefits of PM-KISAN?";

export const directCitations: Citation[] = [
  {
    index: 1,
    scheme: "PM-KISAN",
    section: "Benefits",
    level: "Central",
    url: "https://www.myscheme.gov.in/schemes/pm-kisan",
    retrieved: "2026-12-03",
    score: 0.88,
    excerpt:
      "Eligible landholding farmer families receive income support of ₹6,000 per year in three equal instalments, subject to the scheme's eligibility conditions.",
  },
  {
    index: 2,
    scheme: "PM-KISAN",
    section: "Eligibility",
    level: "Central",
    url: "https://www.myscheme.gov.in/schemes/pm-kisan",
    retrieved: "2026-12-03",
    score: 0.79,
    excerpt:
      "Eligibility and exclusions are defined by the scheme. Confirm the current rules and required documents using the linked official source.",
  },
];