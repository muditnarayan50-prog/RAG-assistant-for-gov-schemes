import { Fragment } from "react";
import Markdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { safeExternalUrl } from "../lib/format";
import type { Citation } from "../types/answer";
import { CitationButton } from "./CitationButton";

interface MarkdownAnswerProps {
  text: string;
  citations: Citation[];
  selectedKey: string | null;
  onSelect: (citation: Citation) => void;
}

export function MarkdownAnswer({ text, citations, selectedKey, onSelect }: MarkdownAnswerProps) {
  function renderChildren(children: React.ReactNode): React.ReactNode {
    if (Array.isArray(children)) {
      return children.map((child, index) => <Fragment key={index}>{renderChildren(child)}</Fragment>);
    }
    if (typeof children !== "string") return children;
    if (citations.length === 0) return children;

    const tokens = citations.flatMap((citation) => [
      `[${citation.index}]`,
      `【${citation.index}】`,
    ]);
    const pattern = new RegExp(`(${tokens.map((token) => token.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")).join("|")})`, "g");
    return children.split(pattern).map((part, index) => {
      const citation = citations.find((item) => part === `[${item.index}]` || part === `【${item.index}】`);
      if (!citation) return <Fragment key={index}>{part}</Fragment>;
      return <CitationButton key={`${citation.citation_key}-${index}`} citation={citation} active={selectedKey === citation.citation_key} onSelect={onSelect} />;
    });
  }

  return (
    <Markdown
      remarkPlugins={[remarkGfm]}
      skipHtml
      components={{
        a({ href, children }) {
          const url = safeExternalUrl(href ?? "");
          if (!url) return <>{children}</>;
          return <a href={url} target="_blank" rel="noreferrer" aria-label={`${String(children)} (opens in a new tab)`}>{children}</a>;
        },
        p({ children }) {
          return <p>{renderChildren(children)}</p>;
        },
        strong({ children }) {
          return <strong>{renderChildren(children)}</strong>;
        },
        em({ children }) {
          return <em>{renderChildren(children)}</em>;
        },
        del({ children }) {
          return <del>{renderChildren(children)}</del>;
        },
        li({ children }) {
          return <li>{renderChildren(children)}</li>;
        },
        td({ children }) {
          return <td>{renderChildren(children)}</td>;
        },
        th({ children }) {
          return <th>{renderChildren(children)}</th>;
        },
        h1({ children }) {
          return <h3>{renderChildren(children)}</h3>;
        },
        h2({ children }) {
          return <h3>{renderChildren(children)}</h3>;
        },
        h3({ children }) {
          return <h3>{renderChildren(children)}</h3>;
        },
        h4({ children }) {
          return <h3>{renderChildren(children)}</h3>;
        },
        h5({ children }) {
          return <h3>{renderChildren(children)}</h3>;
        },
        h6({ children }) {
          return <h3>{renderChildren(children)}</h3>;
        },
        img({ alt }) {
          return alt ? <span>{alt}</span> : null;
        },
      }}
    >
      {text}
    </Markdown>
  );
}
