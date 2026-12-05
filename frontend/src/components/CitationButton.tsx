import type { Citation } from "../types/answer";

interface CitationButtonProps {
  citation: Citation;
  active: boolean;
  onSelect: (citation: Citation) => void;
}

export function CitationButton({ citation, active, onSelect }: CitationButtonProps) {
  return (
    <button
      type="button"
      className={`citation-button${active ? " is-active" : ""}`}
      onClick={() => onSelect(citation)}
      aria-label={`View source ${citation.index}: ${citation.scheme}, ${citation.section}`}
      aria-pressed={active}
    >
      {citation.index}
    </button>
  );
}
