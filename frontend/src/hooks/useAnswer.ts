import { useCallback, useEffect, useRef, useState } from "react";
import { getCapabilities, postAnswer } from "../lib/api";
import { ApiError, isAbortError, toApiError } from "../lib/errors";
import type {
  AnswerRequest,
  Capabilities,
  DisplayedAnswer,
  Provider,
} from "../types/answer";
import { useLocalPreferences } from "./useLocalPreferences";

export type AnswerStatus = "idle" | "pending" | "success" | "error" | "cancelled";

const initialCapabilities: Capabilities = {
  languages: ["English", "Hindi"],
  details: ["brief", "detailed"],
  providers: [{ id: "local", available: true }, { id: "groq", available: false }],
  default_provider: "local",
  question_limit: 1000,
};

export function useAnswer() {
  const preferences = useLocalPreferences();
  const [question, setQuestion] = useState("");
  const [provider, setProvider] = useState<Provider>("local");
  const [capabilities, setCapabilities] = useState(initialCapabilities);
  const [result, setResult] = useState<DisplayedAnswer | null>(null);
  const [status, setStatus] = useState<AnswerStatus>("idle");
  const [error, setError] = useState<ApiError | null>(null);
  const [lastRequest, setLastRequest] = useState<AnswerRequest | null>(null);
  const requestCounter = useRef(0);
  const controller = useRef<AbortController | null>(null);

  useEffect(() => {
    const abort = new AbortController();
    void getCapabilities(abort.signal)
      .then((value) => {
        if (!abort.signal.aborted) setCapabilities(value);
      })
      .catch(() => {
        // Local remains usable when the optional capability check is unavailable.
      });
    return () => abort.abort();
  }, []);

  useEffect(() => () => {
    requestCounter.current += 1;
    controller.current?.abort();
  }, []);

  const submit = useCallback(async (override?: AnswerRequest) => {
    const request = override ?? {
      question: question.trim(),
      language: preferences.language,
      detail: preferences.detail,
      provider,
    };
    if (request.provider === "groq" && !capabilities.providers.some((item) => item.id === "groq" && item.available)) {
      setError(new ApiError("provider_unavailable", "Groq is not configured. Choose Local Ollama and try again.", false));
      setStatus("error");
      return;
    }

    controller.current?.abort();
    const nextController = new AbortController();
    controller.current = nextController;
    requestCounter.current += 1;
    const requestId = requestCounter.current;
    setLastRequest(request);
    setResult(null);
    setError(null);
    setStatus("pending");

    try {
      const response = await postAnswer(request, nextController.signal);
      if (requestCounter.current !== requestId) return;
      setResult({ response, request });
      setStatus("success");
    } catch (caught) {
      if (requestCounter.current !== requestId || isAbortError(caught)) return;
      setError(toApiError(caught));
      setStatus("error");
    }
  }, [capabilities.providers, preferences.detail, preferences.language, provider, question]);

  const stop = useCallback(() => {
    requestCounter.current += 1;
    controller.current?.abort();
    controller.current = null;
    setResult(null);
    setError(null);
    setStatus("cancelled");
  }, []);

  const retry = useCallback(() => {
    if (lastRequest) void submit(lastRequest);
  }, [lastRequest, submit]);

  const reset = useCallback(() => {
    requestCounter.current += 1;
    controller.current?.abort();
    controller.current = null;
    setQuestion("");
    setResult(null);
    setError(null);
    setLastRequest(null);
    setStatus("idle");
  }, []);

  return {
    question,
    setQuestion,
    language: preferences.language,
    setLanguage: preferences.setLanguage,
    detail: preferences.detail,
    provider,
    setProvider,
    capabilities,
    groqAvailable: capabilities.providers.some((item) => item.id === "groq" && item.available),
    result,
    status,
    error,
    isPending: status === "pending",
    submit,
    stop,
    retry,
    reset,
  };
}
