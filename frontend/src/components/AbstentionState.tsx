import { ExternalLink, FileSearch } from "lucide-react";
import type { AnswerRequest, AnswerResult } from "../types/answer";

export function AbstentionState({ answer, request, onEdit }: {
  answer: AnswerResult;
  request: AnswerRequest;
  onEdit: () => void;
}) {
  return (
    <div className="abstention-panel">
      <span className="abstention-icon" aria-hidden="true"><FileSearch size={26} /></span>
      <div className="abstention-copy">
        <h2>We could not find enough supporting information</h2>
        <p>Try naming a scheme or asking about its benefits, eligibility, documents, or application process. You can also check the official myScheme website.</p>
        <p className="localized-not-found" lang={request.language === "Hindi" ? "hi" : "en"}>System response: “{answer.text}”</p>
        {answer.abstain_reason && <p className="abstain-reason">Reason: {answer.abstain_reason.replaceAll("_", " ")}</p>}
        <div className="abstention-actions">
          <button type="button" className="primary-button" onClick={onEdit}>Edit question</button>
          <a className="secondary-link" href="https://www.myscheme.gov.in/" target="_blank" rel="noreferrer" aria-label="Browse myScheme (opens in a new tab)">
            Browse myScheme <ExternalLink size={15} aria-hidden="true" />
          </a>
        </div>
      </div>
    </div>
  );
}
