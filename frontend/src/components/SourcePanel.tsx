import { ChevronRight, ExternalLink, FileText, X } from "lucide-react";
import { formatLocation, formatScore, safeExternalUrl } from "../lib/format";
import type { Citation } from "../types/answer";

interface SourcePanelProps {
  citations: Citation[];
  selectedKey: string | null;
  onSelect: (citation: Citation) => void;
  onClose?: () => void;
}

export function SourcePanel({ citations, selectedKey, onSelect, onClose }: SourcePanelProps) {
  return (
    <aside className="source-panel" aria-label="Answer sources">
      <div className="source-panel-header">
        <div>
          <div className="source-title-row">
            <FileText size={18} aria-hidden="true" />
            <h2>Sources</h2>
            <span className="count-badge">{citations.length}</span>
          </div>
          <p>Exact passages used for this answer</p>
        </div>
        {onClose && (
          <button type="button" className="icon-button source-close" onClick={onClose} aria-label="Close sources">
            <X size={20} aria-hidden="true" />
          </button>
        )}
      </div>
      <div className="source-list">
        {citations.map((citation) => {
          const selected = citation.citation_key === selectedKey;
          const officialUrl = safeExternalUrl(citation.url);
          return (
            <div className={`source-item${selected ? " is-selected" : ""}`} key={citation.citation_key}>
              <button
                type="button"
                className="source-item-button"
                onClick={() => onSelect(citation)}
                aria-label={`[${citation.index}] ${citation.scheme} ${citation.section} Show source passage ${citation.index}:`}
                aria-expanded={selected}
                aria-controls={`source-${citation.citation_key.replace(/[^a-zA-Z0-9_-]/g, "-")}`}
              >
                <span className="source-number">[{citation.index}]</span>{" "}
                <span className="source-item-copy">
                  <strong>{citation.scheme}</strong>{" "}
                  <span>{citation.section}</span>
                </span>
                <ChevronRight className="source-chevron" size={16} aria-hidden="true" />
              </button>
              {selected && (
                <div className="source-detail" id={`source-${citation.citation_key.replace(/[^a-zA-Z0-9_-]/g, "-")}`}>
                  <p className="source-passage">{citation.text}</p>
                  <dl className="source-meta">
                    <div><dt>Location</dt><dd>{formatLocation(citation.level, citation.state)}</dd></div>
                    <div><dt>Retrieved</dt><dd>{citation.retrieved}</dd></div>
                    <div><dt>Dense score</dt><dd>{formatScore(citation.score)}</dd></div>
                  </dl>
                  {officialUrl && (
                    <a
                      href={officialUrl}
                      target="_blank"
                      rel="noreferrer"
                      className="official-link"
                      aria-label={`Open official source for ${citation.scheme} (opens in a new tab)`}
                    >
                      Open official source <ExternalLink size={14} aria-hidden="true" />
                    </a>
                  )}
                </div>
              )}
            </div>
          );
        })}
      </div>
    </aside>
  );
}
