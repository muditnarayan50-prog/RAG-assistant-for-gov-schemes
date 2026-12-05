export type Language = "English" | "Hindi";
export type AnswerDetail = "brief" | "detailed";
export type Provider = "local" | "groq";
export type AnswerMode = "direct" | "list";

export interface AnswerRequest {
  question: string;
  language: Language;
  detail: AnswerDetail;
  provider: Provider;
}

export interface Citation {
  index: number;
  citation_key: string;
  chunk_id: string;
  slug: string;
  scheme: string;
  section: string;
  level: string | null;
  state: string | null;
  url: string;
  retrieved: string;
  score: number;
  text: string;
}

export interface DiscoveredScheme {
  slug: string;
  name: string;
  level: string | null;
  state: string | null;
  score: number;
  sections: string[];
  url: string;
  retrieved: string;
  citation_numbers: number[];
  passages: Array<{
    chunk_id: string;
    citation_numbers: number[];
  }>;
}

export interface DiscoveryMetadata {
  eligible_scheme_count: number;
  scope_source: string;
  truncated: boolean;
}

export interface ResolvedQuestion {
  question_type: string;
  slug: string | null;
  candidate_slugs: string[];
  matched_tags: Record<string, string[]>;
  raw_match: string | Record<string, unknown> | null;
}

export interface AnswerResult {
  text: string;
  answer_mode: AnswerMode;
  abstained: boolean;
  abstain_reason: string | null;
  best_score: number;
  retrieved_chunks: number;
  provider: Provider;
  language: Language;
  resolved_question: ResolvedQuestion | null;
  citations: Citation[];
  discovered_schemes?: DiscoveredScheme[] | null;
  discovery?: DiscoveryMetadata | null;
}

export interface AnswerResponse {
  request_id: string;
  question: string;
  answer: AnswerResult;
}

export interface DisplayedAnswer {
  response: AnswerResponse;
  request: AnswerRequest;
}

export type ApiErrorCode =
  | "invalid_request"
  | "provider_unavailable"
  | "model_unavailable"
  | "index_unavailable"
  | "stale_artifacts"
  | "generation_failed"
  | "timeout"
  | "internal_error";

export interface ProviderCapability {
  id: Provider;
  available: boolean;
}

export interface Capabilities {
  languages: Language[];
  details: AnswerDetail[];
  providers: ProviderCapability[];
  default_provider: Provider;
  question_limit: number;
}

export interface Health {
  status: string;
  [key: string]: unknown;
}
