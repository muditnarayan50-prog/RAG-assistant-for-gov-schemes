import { Check, ChevronDown, Database, ShieldCheck } from "lucide-react";
import { formatProvider, formatScore } from "../lib/format";
import type { AnswerRequest, AnswerResult, Citation } from "../types/answer";
import { MarkdownAnswer } from "./MarkdownAnswer";

interface DirectAnswerProps {
  answer: AnswerResult;
  request: AnswerRequest;
  selectedKey: string | null;
  onSelect: (citation: Citation) => void;
}

export function DirectAnswer({ answer, request, selectedKey, onSelect }: DirectAnswerProps) {
  const isHindi = request.language === "Hindi";
  const heading = answer.citations[0]?.scheme
    ?? (isHindi ? "आपका उत्तर" : "Grounded answer");
  return (
    <article className="answer-panel" lang={isHindi ? "hi" : "en"} aria-label="Answer">
      <div className="answer-panel-header">
        <div>
          <span className="answer-type"><Check size={14} aria-hidden="true" />{isHindi ? "उत्तर" : "Answer"}</span>
          <h2>{heading}</h2>
        </div>
        <span className="evidence-status">
          <ShieldCheck size={15} aria-hidden="true" />
          {isHindi ? "स्रोत उपलब्ध" : "Sources available"}
        </span>
      </div>
      <div className="answer-body">
        <MarkdownAnswer text={answer.text} citations={answer.citations} selectedKey={selectedKey} onSelect={onSelect} />
      </div>
      <footer className="answer-footer">
        <span><Database size={15} aria-hidden="true" />{formatProvider(request.provider)} · {answer.retrieved_chunks} passages checked</span>
        <details>
          <summary>Answer details <ChevronDown size={15} aria-hidden="true" /></summary>
          <dl>
            <div><dt>Best dense score</dt><dd>{formatScore(answer.best_score)}</dd></div>
            <div><dt>Answer mode</dt><dd>{answer.answer_mode === "direct" ? "Direct" : "List"}</dd></div>
            <div><dt>Provider</dt><dd>{formatProvider(request.provider)}</dd></div>
            <div><dt>Language</dt><dd>{request.language}</dd></div>
            <div><dt>Detail</dt><dd>{request.detail}</dd></div>
          </dl>
        </details>
      </footer>
    </article>
  );
}
