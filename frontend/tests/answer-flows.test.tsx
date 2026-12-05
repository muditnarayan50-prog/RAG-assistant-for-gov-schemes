import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import App from "../src/App";
import { getCapabilities, postAnswer } from "../src/lib/api";
import { ApiError } from "../src/lib/errors";
import {
  directResponse,
  discoveryResponse,
  localCapabilities,
} from "../src/test/fixtures";
import type { AnswerRequest, AnswerResponse, Capabilities } from "../src/types/answer";

vi.mock("../src/lib/api", () => ({
  getCapabilities: vi.fn(),
  getHealth: vi.fn(),
  postAnswer: vi.fn(),
}));

const mockedPost = vi.mocked(postAnswer);
const mockedCapabilities = vi.mocked(getCapabilities);

function deferred<T>() {
  let resolve!: (value: T) => void;
  let reject!: (reason?: unknown) => void;
  const promise = new Promise<T>((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

async function ask(question = "What are PM-KISAN benefits?") {
  const user = userEvent.setup();
  await user.type(screen.getByLabelText(/your question about government schemes/i), question);
  await user.click(screen.getByRole("button", { name: /find answer/i }));
  return user;
}

beforeEach(() => {
  mockedCapabilities.mockResolvedValue(localCapabilities);
  mockedPost.mockReset();
});

describe("live answer rendering", () => {
  it("starts empty without mock answers or a preview bar", async () => {
    render(<App />);
    expect(screen.getByLabelText(/your question about government schemes/i)).toHaveValue("");
    expect(screen.queryByText(/sample data/i)).not.toBeInTheDocument();
    expect(screen.queryByRole("heading", { name: "Scheme options" })).not.toBeInTheDocument();
    expect(screen.queryByText(/₹6,000/)).not.toBeInTheDocument();
    await waitFor(() => expect(mockedCapabilities).toHaveBeenCalled());
  });

  it("renders direct Markdown, maps returned citations, and exposes exact passages", async () => {
    const response = directResponse();
    const pending = deferred<AnswerResponse>();
    mockedPost.mockReturnValue(pending.promise);
    render(<App />);
    const user = await ask();

    expect(screen.getByRole("button", { name: "Stop" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /searching/i })).toBeDisabled();
    pending.resolve(response);
    expect(await screen.findByText("₹6,000 per year", { exact: false })).toBeInTheDocument();
    expect(screen.getByText("Benefit:", { exact: false })).toBeInTheDocument();
    expect(document.querySelector("script")).toBeNull();
    expect(screen.queryByRole("link", { name: /details/i })).not.toBeInTheDocument();
    expect(screen.getByText("PM-KISAN — Benefits Exact benefit passage.")).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "View source 2: PM-KISAN, Eligibility" }));
    expect(screen.getByText("PM-KISAN — Eligibility Exact eligibility passage.")).toBeInTheDocument();

    await user.clear(screen.getByLabelText(/your question about government schemes/i));
    await user.type(screen.getByLabelText(/your question about government schemes/i), "An edited draft");
    await user.selectOptions(screen.getByLabelText("Answer language"), "Hindi");
    expect(screen.getByText("What are PM-KISAN benefits?", { selector: ".result-heading p" })).toBeInTheDocument();
    expect(screen.getByRole("article", { name: "Answer" })).toHaveAttribute("lang", "en");
    expect(screen.queryByText("An edited draft", { selector: ".result-heading p" })).not.toBeInTheDocument();
  });

  it("renders plain answer text without citations as a single text node", async () => {
    const response = directResponse();
    response.answer.text = "Plain answer without citations.";
    response.answer.citations = [];
    mockedPost.mockResolvedValue(response);
    render(<App />);
    await ask();

    const paragraph = await screen.findByText("Plain answer without citations.");
    expect(paragraph.closest("p")?.childNodes).toHaveLength(1);
  });

  it("maps citations inside Markdown emphasis", async () => {
    const response = directResponse();
    response.answer.text = "**Important [1]**";
    mockedPost.mockResolvedValue(response);
    render(<App />);
    await ask();

    expect(await screen.findByRole("button", { name: "View source 1: PM-KISAN, Benefits" })).toBeInTheDocument();
  });

  it("uses structured list metadata and keeps every non-positional scheme citation", async () => {
    mockedPost.mockResolvedValue(discoveryResponse());
    render(<App />);
    const user = await ask("What schemes help senior citizens?");

    expect(await screen.findByRole("heading", { name: "Scheme options" })).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: "Senior Pension" })).toBeInTheDocument();
    expect(screen.queryByText(/- Senior Pension \(State\)/)).not.toBeInTheDocument();
    expect(screen.getAllByRole("button", { name: "View source 4: Senior Pension, Benefits" })).toHaveLength(1);
    await user.click(screen.getByRole("button", { name: "View source 7: Senior Pension, Eligibility" }));
    expect(screen.getByText("Senior exact eligibility passage.", { selector: ".source-passage" })).toBeInTheDocument();
    expect(screen.queryByText("Senior exact benefits passage.", { selector: ".source-passage" })).not.toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "Open sources for Senior Pension" }));
    expect(screen.getByText("Senior exact benefits passage.", { selector: ".source-passage" })).toBeInTheDocument();

    await user.type(screen.getByLabelText("Filter schemes"), "no matching scheme");
    expect(screen.getByRole("heading", { name: "No schemes match these filters" })).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Reset filters" }));
    expect(screen.getByRole("heading", { name: "Atal Pension" })).toBeInTheDocument();
  });

  it("renders safe mobile source selection and preserves whitespace in exact passages", async () => {
    const response = directResponse();
    response.answer.text = "Second citation [2]";
    window.matchMedia = vi.fn().mockReturnValue({ matches: true, media: "(max-width: 1199px)", addEventListener: vi.fn(), removeEventListener: vi.fn() });
    mockedPost.mockResolvedValue(response);
    render(<App />);
    const user = await ask();
    await screen.findByRole("button", { name: "View source 2: PM-KISAN, Eligibility" });
    await user.click(screen.getByRole("button", { name: "View source 2: PM-KISAN, Eligibility" }));
    const sheet = await screen.findByRole("dialog", { name: "Sources" });
    expect(sheet).toHaveTextContent("PM-KISAN — Eligibility Exact eligibility passage.");
    await user.click(screen.getByRole("button", { name: "Close sources" }));
    expect(screen.queryByRole("dialog", { name: "Sources" })).not.toBeInTheDocument();
  });

  it("resets source and mobile sheet selection when a new result arrives", async () => {
    window.matchMedia = vi.fn().mockReturnValue({ matches: true, media: "(max-width: 1199px)", addEventListener: vi.fn(), removeEventListener: vi.fn() });
    const firstResponse = directResponse();
    firstResponse.answer.text = "Both citations [1] [2]";
    mockedPost.mockResolvedValueOnce(firstResponse);
    render(<App />);
    const user = await ask();
    await user.click(await screen.findByRole("button", { name: "View source 2: PM-KISAN, Eligibility" }));
    expect(await screen.findByRole("dialog", { name: "Sources" })).toHaveTextContent("Exact eligibility passage.");
    await user.click(screen.getByRole("button", { name: "Close sources" }));

    const nextResponse = directResponse();
    nextResponse.request_id = "next-request";
    nextResponse.answer.text = "A new answer [1]";
    mockedPost.mockResolvedValueOnce(nextResponse);
    await user.click(screen.getByRole("button", { name: "Find answer" }));
    expect(await screen.findByText("A new answer")).toBeInTheDocument();
    expect(screen.queryByRole("dialog", { name: "Sources" })).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: "[1] PM-KISAN Benefits Show source passage 1:" })).toHaveAttribute("aria-expanded", "true");
    expect(screen.getByText("Exact benefit passage.", { exact: false, selector: ".source-passage" })).toBeInTheDocument();
  });

  it("renders abstention from its flag and preserves the localized backend text", async () => {
    const response = directResponse();
    response.question = "A question with a scheme-like name";
    response.answer = {
      ...response.answer,
      text: "नहीं मिला",
      language: "Hindi",
      abstained: true,
      abstain_reason: "low_score",
      citations: [],
      discovered_schemes: null,
    };
    mockedPost.mockResolvedValue(response);
    render(<App />);
    await userEvent.selectOptions(screen.getByLabelText("Answer language"), "Hindi");
    await ask(response.question);

    expect(await screen.findByRole("heading", { name: "We could not find enough supporting information" })).toBeInTheDocument();
    expect(screen.getByText("System response:", { exact: false })).toHaveTextContent("“नहीं मिला”");
    expect(screen.getByText("System response:", { exact: false })).toHaveAttribute("lang", "hi");
    expect(screen.getByText(response.question, { selector: ".result-heading p" })).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Sources" })).not.toBeInTheDocument();
  });
});

describe("request states", () => {
  it("uses generic pending copy and retries a safe failure with the original request", async () => {
    const pending = deferred<AnswerResponse>();
    mockedPost.mockReturnValueOnce(pending.promise);
    render(<App />);
    const user = await ask();

    expect(screen.getByRole("heading", { name: "Searching and preparing your answer…" })).toBeInTheDocument();
    expect(screen.queryByText(/reranking|validating citations/i)).not.toBeInTheDocument();
    pending.reject(new ApiError("model_unavailable", "The local Ollama model is unavailable. Start Ollama and try again.", true, "failed-request"));
    expect(await screen.findByRole("alert")).toHaveTextContent("Start Ollama and try again.");
    expect(screen.getByLabelText(/your question about government schemes/i)).toHaveValue("What are PM-KISAN benefits?");

    mockedPost.mockResolvedValueOnce(directResponse());
    await user.click(screen.getByRole("button", { name: "Retry" }));
    expect(await screen.findByText("₹6,000 per year", { exact: false })).toBeInTheDocument();
    expect(mockedPost).toHaveBeenLastCalledWith(
      expect.objectContaining<Partial<AnswerRequest>>({ question: "What are PM-KISAN benefits?", provider: "local" }),
      expect.any(AbortSignal),
    );
  });

  it("stops the browser request and ignores a response that arrives afterward", async () => {
    const pending = deferred<AnswerResponse>();
    mockedPost.mockReturnValue(pending.promise);
    render(<App />);
    const user = await ask();
    await user.click(screen.getByRole("button", { name: "Stop" }));

    expect(screen.getByText("Answer request stopped.")).toBeInTheDocument();
    expect(screen.getByText(/may not immediately stop local Ollama computation/i)).toBeInTheDocument();
    pending.resolve(directResponse());
    await waitFor(() => expect(screen.queryByText("₹6,000 per year", { exact: false })).not.toBeInTheDocument());
    expect(screen.getByLabelText(/your question about government schemes/i)).toHaveValue("What are PM-KISAN benefits?");
    expect(screen.getByRole("button", { name: "Try again" })).toBeInTheDocument();
  });

  it("ignores an earlier request after stopping and submitting again", async () => {
    const first = deferred<AnswerResponse>();
    const second = deferred<AnswerResponse>();
    mockedPost.mockReturnValueOnce(first.promise).mockReturnValueOnce(second.promise);
    render(<App />);
    const user = await ask("First question");
    await user.click(screen.getByRole("button", { name: "Stop" }));
    await user.clear(screen.getByLabelText(/your question about government schemes/i));
    await user.type(screen.getByLabelText(/your question about government schemes/i), "Second question");
    await user.click(screen.getByRole("button", { name: "Find answer" }));
    second.resolve({ ...directResponse(), question: "Second question", answer: { ...directResponse().answer, text: "Latest answer [1]" } });
    expect(await screen.findByText("Latest answer")).toBeInTheDocument();
    first.resolve({ ...directResponse(), question: "First question", answer: { ...directResponse().answer, text: "Stale answer [1]" } });
    await waitFor(() => expect(screen.queryByText("Stale answer")).not.toBeInTheDocument());
    expect(screen.getByText("Second question", { selector: ".result-heading p" })).toBeInTheDocument();
  });
});

describe("provider and preferences", () => {
  it("disables unconfigured Groq and never selects it from the backend default", async () => {
    mockedCapabilities.mockResolvedValue({ ...localCapabilities, default_provider: "groq" });
    const user = userEvent.setup();
    render(<App />);
    await user.click(screen.getByRole("button", { name: "Open settings" }));
    expect(await screen.findByRole("radio", { name: /Groq cloud/i })).toBeDisabled();
    expect(screen.getByRole("radio", { name: /Local Ollama/i })).toBeChecked();
  });

  it("requires an explicit Groq choice, warns before submit, and freezes result metadata", async () => {
    const groqCapabilities: Capabilities = {
      ...localCapabilities,
      providers: [{ id: "local", available: true }, { id: "groq", available: true }],
    };
    mockedCapabilities.mockResolvedValue(groqCapabilities);
    mockedPost.mockImplementation(async (request) => ({
      ...directResponse(),
      answer: { ...directResponse().answer, provider: request.provider },
    }));
    const user = userEvent.setup();
    render(<App />);
    await user.click(screen.getByRole("button", { name: "Open settings" }));
    const groq = await screen.findByRole("radio", { name: /Groq cloud/i });
    await waitFor(() => expect(groq).toBeEnabled());
    await user.click(groq);
    expect(screen.getByText(/Cloud mode sends your question and retrieved passages to Groq/, { selector: ".settings-body .cloud-warning p" })).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Done" }));
    expect(screen.getByText("Cloud mode", { selector: ".privacy-pill" })).toBeInTheDocument();
    expect(screen.getByText(/Do not enter sensitive or personal information/, { selector: ".submit-cloud-warning p" })).toBeInTheDocument();

    await ask();
    expect(await screen.findByText("₹6,000 per year", { exact: false })).toBeInTheDocument();
    expect(mockedPost).toHaveBeenLastCalledWith(expect.objectContaining({ provider: "groq" }), expect.any(AbortSignal));

    await user.click(screen.getByRole("button", { name: "Open settings" }));
    await user.click(screen.getByRole("radio", { name: /Local Ollama/i }));
    await user.click(screen.getByRole("button", { name: "Done" }));
    expect(screen.getByText(/Groq cloud · 2 passages checked/)).toBeInTheDocument();
  });

  it("persists language and always uses detailed answers", async () => {
    const user = userEvent.setup();
    window.localStorage.setItem(
      "scheme-assistant.preferences.v1",
      JSON.stringify({ language: "English", detail: "brief" }),
    );
    const first = render(<App />);
    await user.selectOptions(screen.getByLabelText("Answer language"), "Hindi");
    await waitFor(() =>
      expect(window.localStorage.getItem("scheme-assistant.preferences.v1")).toBe(
        '{"language":"Hindi","detail":"detailed"}',
      ),
    );
    await user.type(screen.getByLabelText(/your question about government schemes/i), "Private question");
    expect(screen.getByLabelText(/your question about government schemes/i)).toHaveValue("Private question");
    first.unmount();

    render(<App />);
    expect(screen.getByLabelText("Answer language")).toHaveValue("Hindi");
    expect(screen.getByText("Detailed answer", { selector: ".detail-static" })).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Brief" })).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Detailed" })).not.toBeInTheDocument();
    expect(screen.getByLabelText(/your question about government schemes/i)).toHaveValue("");
    expect(screen.getByText("Local & private", { selector: ".privacy-pill" })).toBeInTheDocument();
    await waitFor(() => expect(mockedCapabilities).toHaveBeenCalled());
  });

  it("sends detailed requests even when an old brief preference was stored", async () => {
    window.localStorage.setItem(
      "scheme-assistant.preferences.v1",
      JSON.stringify({ language: "English", detail: "brief" }),
    );
    mockedPost.mockResolvedValue(directResponse());
    render(<App />);
    const user = await ask();

    expect(await screen.findByRole("article", { name: "Answer" })).toBeInTheDocument();
    expect(mockedPost).toHaveBeenLastCalledWith(
      expect.objectContaining({ detail: "detailed" }),
      expect.any(AbortSignal),
    );

    await user.click(screen.getByRole("button", { name: "Open settings" }));
    expect(screen.queryByText("Answer detail", { selector: "legend" })).not.toBeInTheDocument();
    expect(screen.getByText("Answers are always generated in detailed mode.")).toBeInTheDocument();
  });
});
