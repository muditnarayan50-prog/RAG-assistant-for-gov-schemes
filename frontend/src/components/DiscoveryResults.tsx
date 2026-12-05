import { ArrowUpRight, BookOpenCheck, MapPin, Search } from "lucide-react";
import { useMemo, useState } from "react";
import type { Citation, DiscoveredScheme } from "../types/answer";
import { formatLocation } from "../lib/format";
import { CitationButton } from "./CitationButton";

interface DiscoveryResultsProps {
  schemes: DiscoveredScheme[];
  citations: Citation[];
  selectedKey: string | null;
  onSelect: (citation: Citation) => void;
}

export function DiscoveryResults({ schemes, citations, selectedKey, onSelect }: DiscoveryResultsProps) {
  const [locationFilter, setLocationFilter] = useState<"all" | "Central" | "State">("all");
  const [schemeFilter, setSchemeFilter] = useState("");
  const filteredSchemes = useMemo(() => {
    const query = schemeFilter.trim().toLocaleLowerCase();
    return schemes.filter((scheme) => {
      const matchesLocation = locationFilter === "all" || scheme.level === locationFilter;
      const matchesSearch = !query || scheme.name.toLocaleLowerCase().includes(query) || scheme.state?.toLocaleLowerCase().includes(query);
      return matchesLocation && matchesSearch;
    });
  }, [locationFilter, schemeFilter, schemes]);

  return (
    <section className="discovery-panel" aria-labelledby="discovery-title">
      <div className="discovery-header">
        <div>
          <span className="answer-type"><BookOpenCheck size={14} aria-hidden="true" />Scheme discovery</span>
          <h2 id="discovery-title">Scheme options</h2>
          <p>Retrieved schemes for your question. Review each linked source to confirm relevance and eligibility.</p>
        </div>
        <span className="result-count">{filteredSchemes.length} of {schemes.length}</span>
      </div>
      <div className="filter-bar">
        <label className="filter-search">
          <Search size={16} aria-hidden="true" />
          <span className="sr-only">Filter schemes</span>
          <input type="search" value={schemeFilter} onChange={(event) => setSchemeFilter(event.target.value)} placeholder="Filter these results" />
        </label>
        <div className="location-filter" aria-label="Filter by level">
          {(["all", "Central", "State"] as const).map((option) => (
            <button type="button" key={option} className={locationFilter === option ? "is-active" : ""} onClick={() => setLocationFilter(option)} aria-pressed={locationFilter === option}>
              {option === "all" ? "All" : option}
            </button>
          ))}
        </div>
      </div>
      {filteredSchemes.length > 0 ? (
        <div className="scheme-grid">
          {filteredSchemes.map((scheme) => {
            const schemeCitations = scheme.citation_numbers.flatMap((index) => {
              const citation = citations.find((item) => item.index === index);
              return citation ? [citation] : [];
            });
            return (
              <article className={`scheme-card${schemeCitations.some((item) => item.citation_key === selectedKey) ? " is-selected" : ""}`} key={scheme.slug}>
                {schemeCitations.length > 0 && (
                  <button
                    type="button"
                    className="scheme-card-hit"
                    onClick={() => onSelect(schemeCitations[0])}
                    aria-label={`Open sources for ${scheme.name}`}
                  />
                )}
                <div className="scheme-card-top">
                  <span className="location-label"><MapPin size={14} aria-hidden="true" />{formatLocation(scheme.level, scheme.state)}</span>
                  <span className="scheme-citations">
                    {schemeCitations.map((citation) => (
                      <CitationButton citation={citation} active={selectedKey === citation.citation_key} onSelect={onSelect} key={citation.citation_key} />
                    ))}
                  </span>
                </div>
                <h3>{scheme.name}</h3>
                <p>{scheme.sections.join(" · ")}</p>
                <div className="scheme-card-footer"><span>{scheme.level ? `${scheme.level} scheme` : "Scheme information"}</span><ArrowUpRight size={15} aria-hidden="true" /></div>
              </article>
            );
          })}
        </div>
      ) : (
        <div className="empty-filter">
          <Search size={22} aria-hidden="true" />
          <h3>No schemes match these filters</h3>
          <p>Try a different name or show all locations.</p>
          <button type="button" className="secondary-button" onClick={() => { setSchemeFilter(""); setLocationFilter("all"); }}>Reset filters</button>
        </div>
      )}
    </section>
  );
}
