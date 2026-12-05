import type { ApiErrorCode } from "../types/answer";

const errorCodes: ApiErrorCode[] = [
  "invalid_request",
  "provider_unavailable",
  "model_unavailable",
  "index_unavailable",
  "stale_artifacts",
  "generation_failed",
  "timeout",
  "internal_error",
];

export class ApiError extends Error {
  readonly code: ApiErrorCode;
  readonly retryable: boolean;
  readonly requestId?: string;
  readonly status?: number;

  constructor(
    code: ApiErrorCode,
    message: string,
    retryable = false,
    requestId?: string,
    status?: number,
  ) {
    super(message);
    this.name = "ApiError";
    this.code = code;
    this.retryable = retryable;
    this.requestId = requestId;
    this.status = status;
  }
}

export function isAbortError(error: unknown): boolean {
  return error instanceof DOMException && error.name === "AbortError";
}

export function toApiError(error: unknown): ApiError {
  if (error instanceof ApiError) return error;
  if (error instanceof TypeError) {
    return new ApiError(
      "internal_error",
      "Could not reach the local answer service. Check that it is running and try again.",
      true,
    );
  }
  return new ApiError(
    "internal_error",
    "Something went wrong while preparing the answer. Try again.",
    true,
  );
}

export function asErrorCode(value: unknown): ApiErrorCode {
  return errorCodes.includes(value as ApiErrorCode)
    ? (value as ApiErrorCode)
    : "internal_error";
}
