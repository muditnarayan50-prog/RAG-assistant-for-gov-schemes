import { ApiError, asErrorCode, toApiError } from "./errors";
import type {
  AnswerRequest,
  AnswerResponse,
  Capabilities,
  Health,
  Language,
  AnswerDetail,
  Provider,
  ProviderCapability,
} from "../types/answer";

type UnknownRecord = Record<string, unknown>;

function record(value: unknown): UnknownRecord {
  return value !== null && typeof value === "object"
    ? (value as UnknownRecord)
    : {};
}

async function parseJson(response: Response): Promise<UnknownRecord> {
  try {
    return record(await response.json());
  } catch {
    throw new ApiError(
      "internal_error",
      "The local answer service returned an unreadable response. Try again.",
      true,
      undefined,
      response.status,
    );
  }
}

async function requestJson(path: string, init: RequestInit): Promise<UnknownRecord> {
  let response: Response;
  try {
    response = await fetch(path, {
      ...init,
      headers: { Accept: "application/json", ...init.headers },
    });
  } catch (error) {
    if (error instanceof DOMException && error.name === "AbortError") throw error;
    throw toApiError(error);
  }
  const payload = await parseJson(response);
  if (!response.ok || payload.error) {
    const error = record(payload.error);
    throw new ApiError(
      asErrorCode(error.code),
      typeof error.message === "string"
        ? error.message
        : "The answer service could not complete this request.",
      error.retryable === true || response.status === 429 || response.status >= 500,
      typeof payload.request_id === "string" ? payload.request_id : undefined,
      response.status,
    );
  }
  return payload;
}

function stringArray(value: unknown): string[] {
  return Array.isArray(value)
    ? value.filter((item): item is string => typeof item === "string")
    : [];
}

function normalizeProviders(value: unknown): ProviderCapability[] {
  let configured: Provider[] = [];
  if (Array.isArray(value)) {
    configured = value.flatMap((item) => {
      if (typeof item === "string") return item === "local" || item === "groq" ? [item] : [];
      const data = record(item);
      const id = data.id ?? data.provider ?? data.name;
      const available = data.available ?? data.configured ?? data.enabled;
      return (id === "local" || id === "groq") && available === true ? [id] : [];
    });
  } else {
    const data = record(value);
    configured = (["local", "groq"] as const).filter((id) => {
      const item = data[id];
      return item === true || (typeof item === "object" && record(item).available !== false);
    });
  }
  if (!configured.includes("local")) configured.unshift("local");
  return [
    { id: "local", available: configured.includes("local") },
    { id: "groq", available: configured.includes("groq") },
  ];
}

export async function getCapabilities(signal?: AbortSignal): Promise<Capabilities> {
  const payload = await requestJson("/api/capabilities", { method: "GET", signal });
  const languages = stringArray(payload.languages).filter(
    (item): item is Language => item === "English" || item === "Hindi",
  );
  const details = stringArray(payload.details ?? payload.detail_modes).filter(
    (item): item is AnswerDetail => item === "brief" || item === "detailed",
  );
  const providers = normalizeProviders(
    payload.providers ?? payload.available_providers ?? payload.configured_providers,
  );
  const limit = Number(payload.question_limit ?? payload.max_question_length ?? 1000);
  return {
    languages: languages.length ? languages : ["English", "Hindi"],
    details: details.length ? details : ["brief", "detailed"],
    providers,
    // Never inherit a cloud default; this app always starts local.
    default_provider: "local",
    question_limit: Number.isFinite(limit) && limit > 0 ? Math.min(limit, 1000) : 1000,
  };
}

export async function getHealth(signal?: AbortSignal): Promise<Health> {
  return (await requestJson("/api/health", { method: "GET", signal })) as Health;
}

export async function postAnswer(
  request: AnswerRequest,
  signal?: AbortSignal,
): Promise<AnswerResponse> {
  const payload = await requestJson("/api/answers", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ ...request, question: request.question.trim() }),
    signal,
  });
  return payload as unknown as AnswerResponse;
}
