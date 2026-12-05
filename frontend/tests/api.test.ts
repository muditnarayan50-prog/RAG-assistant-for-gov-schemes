import { afterEach, describe, expect, it, vi } from "vitest";
import { getCapabilities, postAnswer } from "../src/lib/api";
import { ApiError } from "../src/lib/errors";
import { directResponse } from "../src/test/fixtures";

afterEach(() => vi.unstubAllGlobals());

describe("typed API boundary", () => {
  it("posts the exact request contract and decodes the response envelope", async () => {
    const fetchMock = vi.fn().mockResolvedValue(new Response(JSON.stringify(directResponse()), {
      status: 200,
      headers: { "Content-Type": "application/json" },
    }));
    vi.stubGlobal("fetch", fetchMock);
    const request = { question: "  What are PM-KISAN benefits?  ", language: "English", detail: "brief", provider: "local" } as const;
    const response = await postAnswer(request);
    expect(fetchMock).toHaveBeenCalledWith("/api/answers", expect.objectContaining({
      method: "POST",
      body: JSON.stringify({ ...request, question: "What are PM-KISAN benefits?" }),
    }));
    expect(response.answer.citations[0].citation_key).toBe("pm-kisan::0");
  });

  it("surfaces safe structured errors with retry metadata and request ID", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response(JSON.stringify({
      request_id: "failed-request",
      error: { code: "timeout", message: "The answer took too long.", retryable: true },
    }), { status: 504, headers: { "Content-Type": "application/json" } })));
    const error = await postAnswer({ question: "Question", language: "English", detail: "brief", provider: "local" }).catch((value: unknown) => value);
    expect(error).toBeInstanceOf(ApiError);
    expect(error).toMatchObject({ code: "timeout", retryable: true, requestId: "failed-request", status: 504 });
  });

  it("accepts the backend boolean provider map and object raw_match metadata", async () => {
    const response = directResponse();
    response.answer.resolved_question = {
      ...response.answer.resolved_question!,
      raw_match: { slug: "pm-kisan", matched: "PM Kisan" },
    };
    vi.stubGlobal("fetch", vi.fn()
      .mockResolvedValueOnce(new Response(JSON.stringify({
        languages: ["English", "Hindi"], details: ["brief", "detailed"],
        providers: { local: true, groq: false }, default_provider: "local",
      }), { status: 200 }))
      .mockResolvedValueOnce(new Response(JSON.stringify(response), { status: 200 })));
    await expect(getCapabilities()).resolves.toMatchObject({ providers: [{ id: "local", available: true }, { id: "groq", available: false }] });
    await expect(postAnswer({ question: "Question", language: "English", detail: "brief", provider: "local" })).resolves.toMatchObject({ answer: { resolved_question: { raw_match: { slug: "pm-kisan" } } } });
  });

  it("normalizes provider capability strings without enabling Groq implicitly", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response(JSON.stringify({
      languages: ["English", "Hindi"],
      detail_modes: ["brief", "detailed"],
      available_providers: ["local"],
      default_provider: "groq",
      question_limit: 1000,
    }), { status: 200 })));
    const capabilities = await getCapabilities();
    expect(capabilities).toEqual({
      languages: ["English", "Hindi"],
      details: ["brief", "detailed"],
      providers: [{ id: "local", available: true }, { id: "groq", available: false }],
      default_provider: "local",
      question_limit: 1000,
    });
  });
});
