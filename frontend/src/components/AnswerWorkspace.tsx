import * as Dialog from "@radix-ui/react-dialog";
import { FileText, RotateCcw } from "lucide-react";
import type { DisplayedAnswer, Citation } from "../types/answer";
import { useDialogFocusRestore } from "../hooks/useDialogFocusRestore";
import { AbstentionState } from "./AbstentionState";
import { DirectAnswer } from "./DirectAnswer";
import { DiscoveryResults } from "./DiscoveryResults";
import { SourcePanel } from "./SourcePanel";

interface AnswerWorkspaceProps {
  result: DisplayedAnswer;
  selectedKey: string | null;
  onSelect: (citation: Citation) => void;
  sheetOpen: boolean;
  setSheetOpen: (open: boolean) => void;
  onReset: () => void;
  onEdit: () => void;
}

export function AnswerWorkspace({ result, selectedKey, onSelect, sheetOpen, setSheetOpen, onReset, onEdit }: AnswerWorkspaceProps) {
  const { answer } = result.response;
  const abstained = answer.abstained;
  const sourceDialogFocus = useDialogFocusRestore();
  const sources = !abstained && answer.citations.length > 0 ? (
    <SourcePanel citations={answer.citations} selectedKey={selectedKey} onSelect={onSelect} />
  ) : null;

  return (
    <section className="result-section" aria-label="Answer workspace">
      <div className="result-heading">
        <div><span className="result-label">Your question</span><p lang={result.request.language === "Hindi" ? "hi" : "en"}>{result.request.question}</p></div>
        <div className="result-actions">
          {sources && (
            <button type="button" className="secondary-button mobile-source-trigger" onClick={() => setSheetOpen(true)}>
              <FileText size={16} aria-hidden="true" />Sources
            </button>
          )}
          <button type="button" className="secondary-button" onClick={onReset}><RotateCcw size={16} aria-hidden="true" />New question</button>
        </div>
      </div>
      <div className="result-arrival" role="status"><span className="sr-only">Answer ready</span></div>
      {abstained ? (
        <AbstentionState answer={answer} request={result.request} onEdit={onEdit} />
      ) : (
        <div className="answer-layout">
          <div className="answer-column">
            {answer.answer_mode === "list" && answer.discovered_schemes?.length ? (
              <DiscoveryResults schemes={answer.discovered_schemes} citations={answer.citations} selectedKey={selectedKey} onSelect={onSelect} />
            ) : (
              <DirectAnswer answer={answer} request={result.request} selectedKey={selectedKey} onSelect={onSelect} />
            )}
          </div>
          {sources && <div className="desktop-sources">{sources}</div>}
        </div>
      )}
      {sources && (
        <Dialog.Root open={sheetOpen} onOpenChange={setSheetOpen}>
          <Dialog.Portal>
            <Dialog.Overlay className="dialog-overlay" />
            <Dialog.Content className="source-sheet" {...sourceDialogFocus}>
              <Dialog.Title className="sr-only">Sources</Dialog.Title>
              <Dialog.Description className="sr-only">Passages used for this answer</Dialog.Description>
              <SourcePanel citations={answer.citations} selectedKey={selectedKey} onSelect={onSelect} onClose={() => setSheetOpen(false)} />
            </Dialog.Content>
          </Dialog.Portal>
        </Dialog.Root>
      )}
    </section>
  );
}
