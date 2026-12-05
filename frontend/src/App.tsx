import { useRef, useState } from "react";
import * as Dialog from "@radix-ui/react-dialog";
import {
  ArrowRight,
  BookOpenCheck,
  Check,
  ChevronDown,
  CircleAlert,
  CircleHelp,
  Cloud,
  FileText,
  Info,
  Laptop,
  LoaderCircle,
  LockKeyhole,
  Search,
  Settings2,
  ShieldCheck,
  X,
} from "lucide-react";
import { AnswerWorkspace } from "./components/AnswerWorkspace";
import { useAnswer } from "./hooks/useAnswer";
import { useDialogFocusRestore } from "./hooks/useDialogFocusRestore";
import { useSourceSelection } from "./hooks/useSourceSelection";

const examples = [
  "What are the benefits of PM-KISAN?",
  "What schemes help senior citizens?",
  "पीएम-किसान योजना के लाभ क्या हैं?",
];

function App() {
  const answer = useAnswer();
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [howItWorksOpen, setHowItWorksOpen] = useState(false);
  const [inputError, setInputError] = useState("");
  const questionRef = useRef<HTMLTextAreaElement>(null);
  const settingsDialogFocus = useDialogFocusRestore();
  const howDialogFocus = useDialogFocusRestore();
  const sources = useSourceSelection(answer.result?.response.answer.citations ?? [], answer.result?.response.request_id ?? "");

  function submitQuestion(event: React.FormEvent) {
    event.preventDefault();
    const question = answer.question.trim();
    if (!question) {
      setInputError("Enter a question to continue.");
      questionRef.current?.focus();
      return;
    }
    setInputError("");
    void answer.submit();
  }

  function resetQuestion() {
    answer.reset();
    setInputError("");
    window.setTimeout(() => questionRef.current?.focus(), 0);
  }

  return (
    <div className="app-shell">
      <header className="app-header">
        <div className="header-inner">
          <button type="button" className="brand" onClick={resetQuestion}>
            <span className="brand-mark" aria-hidden="true"><BookOpenCheck size={23} strokeWidth={1.8} /></span>
            <span className="brand-copy"><strong>Scheme Assistant</strong><span>Answers grounded in official scheme information</span></span>
          </button>
          <nav className="header-actions" aria-label="Application controls">
            <button type="button" className="header-button how-button" onClick={() => setHowItWorksOpen(true)}>
              <CircleHelp size={17} aria-hidden="true" />How it works
            </button>
            <span className={`privacy-pill${answer.provider === "groq" ? " is-cloud" : ""}`}>
              {answer.provider === "local" ? <LockKeyhole size={14} aria-hidden="true" /> : <Cloud size={14} aria-hidden="true" />}
              {answer.provider === "local" ? "Local & private" : "Cloud mode"}
            </span>
            <button type="button" className="icon-button settings-button" onClick={() => setSettingsOpen(true)} aria-label="Open settings">
              <Settings2 size={20} aria-hidden="true" />
            </button>
          </nav>
        </div>
      </header>

      <main className="main-shell">
        <section className="question-section" aria-labelledby="question-title">
          <div className="question-heading">
            <h1 id="question-title">What would you like to know?</h1>
            <p>Ask about a scheme, or explore options for a beneficiary group.</p>
          </div>
          <form className="question-card" onSubmit={submitQuestion}>
            <label className="sr-only" htmlFor="question-input">Your question about government schemes</label>
            <textarea
              id="question-input"
              ref={questionRef}
              value={answer.question}
              onChange={(event) => { answer.setQuestion(event.target.value); if (inputError) setInputError(""); }}
              placeholder="For example, what schemes help persons with disabilities?"
              rows={3}
              maxLength={answer.capabilities.question_limit}
              aria-invalid={Boolean(inputError)}
              aria-describedby={inputError ? "question-error" : undefined}
              onKeyDown={(event) => {
                if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) event.currentTarget.form?.requestSubmit();
              }}
            />
            {inputError && <p className="input-error" id="question-error" role="alert"><CircleAlert size={15} aria-hidden="true" />{inputError}</p>}
            <div className="question-toolbar">
              <div className="question-options">
                <label className="compact-select">
                  <span className="sr-only">Answer language</span>
                  <select value={answer.language} onChange={(event) => answer.setLanguage(event.target.value as "English" | "Hindi")}>
                    <option>English</option><option>Hindi</option>
                  </select>
                  <ChevronDown size={15} aria-hidden="true" />
                </label>
                <span className="detail-static">Detailed answer</span>
              </div>
              <div className="submission-actions">
                {answer.isPending && (
                  <button type="button" className="secondary-button stop-button" onClick={answer.stop}><X size={17} aria-hidden="true" />Stop</button>
                )}
                <button type="submit" className="primary-button" disabled={answer.isPending}>
                  {answer.isPending ? <LoaderCircle className="spin" size={17} aria-hidden="true" /> : <Search size={17} aria-hidden="true" />}
                  {answer.isPending ? "Searching…" : "Find answer"}
                  {!answer.isPending && <ArrowRight size={17} aria-hidden="true" />}
                </button>
              </div>
            </div>
          </form>
          {answer.provider === "groq" && (
            <div className="cloud-warning submit-cloud-warning" role="note">
              <CircleAlert size={18} aria-hidden="true" />
              <p>Cloud mode sends your question and retrieved passages to Groq when you submit. Do not enter sensitive or personal information.</p>
            </div>
          )}
          <div className="examples-row">
            <span>Try an example</span>
            <div className="example-list">
              {examples.map((example) => (
                <button type="button" className="example-chip" key={example} onClick={() => { answer.setQuestion(example); answer.setLanguage(example.startsWith("पी") ? "Hindi" : "English"); setInputError(""); }} lang={example.startsWith("पी") ? "hi" : undefined}>{example}</button>
              ))}
            </div>
          </div>
          <p className="trust-note"><ShieldCheck size={16} aria-hidden="true" />Answers come from your local scheme index. Confirm current details against the linked official source.</p>
        </section>

        {answer.isPending && (
          <section className="loading-panel" aria-live="polite">
            <LoaderCircle className="spin" size={24} aria-hidden="true" />
            <div><h2>Searching and preparing your answer…</h2><p>This can take longer when a local model is generating an answer.</p></div>
          </section>
        )}
        {answer.status === "error" && answer.error && (
          <section className="error-panel" role="alert">
            <CircleAlert size={23} aria-hidden="true" />
            <div><h2>We could not prepare your answer</h2><p>{answer.error.message}</p><p className="request-id">Reference: {answer.error.requestId ?? "not provided"}</p></div>
            <button type="button" className="secondary-button" onClick={answer.retry}>Retry</button>
          </section>
        )}
        {answer.status === "cancelled" && (
          <section className="cancelled-panel" role="status">
            <div><h2>Answer request stopped.</h2><p>Your question is still available. Stopping the browser request may not immediately stop local Ollama computation.</p></div>
            <button type="button" className="secondary-button" onClick={answer.retry}>Try again</button>
          </section>
        )}
        {answer.status === "success" && answer.result && (
          <AnswerWorkspace result={answer.result} selectedKey={sources.selectedKey} onSelect={sources.selectSource} sheetOpen={sources.sheetOpen} setSheetOpen={sources.setSheetOpen} onReset={resetQuestion} onEdit={() => questionRef.current?.focus()} />
        )}
      </main>

      <footer className="app-footer"><p>Data source: myScheme.gov.in · Use linked official sources to confirm current scheme details.</p></footer>

      <Dialog.Root open={settingsOpen} onOpenChange={setSettingsOpen}>
        <Dialog.Portal>
          <Dialog.Overlay className="dialog-overlay" />
          <Dialog.Content className="dialog-content settings-dialog" {...settingsDialogFocus}>
            <div className="dialog-header">
              <div><Dialog.Title>Settings</Dialog.Title><Dialog.Description>Choose how answers are prepared and displayed.</Dialog.Description></div>
              <Dialog.Close className="icon-button" aria-label="Close settings"><X size={20} aria-hidden="true" /></Dialog.Close>
            </div>
            <div className="settings-body">
              <fieldset>
                <legend>Language</legend>
                <div className="radio-grid two-columns">
                  {(["English", "Hindi"] as const).map((option) => (
                    <label className={`radio-option${answer.language === option ? " is-selected" : ""}`} key={option}>
                      <input type="radio" name="language" value={option} checked={answer.language === option} onChange={() => answer.setLanguage(option)} />
                      <span>{option}</span>{answer.language === option && <Check size={16} aria-hidden="true" />}
                    </label>
                  ))}
                </div>
              </fieldset>
              <p className="settings-mode-note">
                <Info size={16} aria-hidden="true" />
                Answers are always generated in detailed mode.
              </p>
              <fieldset>
                <legend>Answer provider</legend>
                <div className="provider-options">
                  <label className={`provider-option${answer.provider === "local" ? " is-selected" : ""}`}>
                    <input type="radio" name="provider" value="local" checked={answer.provider === "local"} onChange={() => answer.setProvider("local")} />
                    <Laptop size={20} aria-hidden="true" /><span><strong>Local Ollama</strong><small>Private by default. Questions stay on this machine.</small></span>
                    {answer.provider === "local" && <Check size={17} aria-hidden="true" />}
                  </label>
                  <label className={`provider-option${answer.provider === "groq" ? " is-selected" : ""}${!answer.groqAvailable ? " is-unavailable" : ""}`}>
                    <input type="radio" name="provider" value="groq" checked={answer.provider === "groq"} disabled={!answer.groqAvailable} onChange={() => answer.setProvider("groq")} />
                    <Cloud size={20} aria-hidden="true" /><span><strong>Groq cloud</strong><small>{answer.groqAvailable ? "Faster generation, but sends data to Groq." : "Not configured. Add a Groq API key on the local server to enable it."}</small></span>
                    {answer.provider === "groq" && <Check size={17} aria-hidden="true" />}
                  </label>
                </div>
              </fieldset>
              {answer.provider === "groq" && (
                <div className="cloud-warning" role="note"><CircleAlert size={18} aria-hidden="true" /><p>Cloud mode sends your question and retrieved passages to Groq. Do not enter sensitive or personal information.</p></div>
              )}
            </div>
            <div className="dialog-footer"><Dialog.Close className="primary-button">Done</Dialog.Close></div>
          </Dialog.Content>
        </Dialog.Portal>
      </Dialog.Root>

      <Dialog.Root open={howItWorksOpen} onOpenChange={setHowItWorksOpen}>
        <Dialog.Portal>
          <Dialog.Overlay className="dialog-overlay" />
          <Dialog.Content className="dialog-content how-dialog" {...howDialogFocus}>
            <div className="dialog-header">
              <div><Dialog.Title>How this assistant works</Dialog.Title><Dialog.Description>Answers are grounded in retrieved scheme information.</Dialog.Description></div>
              <Dialog.Close className="icon-button" aria-label="Close explanation"><X size={20} aria-hidden="true" /></Dialog.Close>
            </div>
            <div className="how-steps">
              <div className="how-step"><Search size={20} aria-hidden="true" /><div><h3>Search the local index</h3><p>Your question is matched against prepared official scheme passages stored on this machine.</p></div></div>
              <div className="how-step"><FileText size={20} aria-hidden="true" /><div><h3>Answer from retrieved evidence</h3><p>The answer uses the strongest passages, with citations that stay connected to their source schemes.</p></div></div>
              <div className="how-step"><ShieldCheck size={20} aria-hidden="true" /><div><h3>Abstain when support is weak</h3><p>If evidence or citation checks fail, the assistant says it could not find an answer instead of guessing.</p></div></div>
            </div>
            <p className="how-note"><Info size={16} aria-hidden="true" />This is an informational tool, not an official eligibility decision. Confirm current details with the linked source.</p>
            <div className="dialog-footer"><Dialog.Close className="primary-button">Got it</Dialog.Close></div>
          </Dialog.Content>
        </Dialog.Portal>
      </Dialog.Root>
    </div>
  );
}

export default App;
